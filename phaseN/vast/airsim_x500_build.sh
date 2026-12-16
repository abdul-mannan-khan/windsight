#!/bin/bash
# Build AirSim v1.8.1 Blocks (Linux, packaged) with the X500 frame patch (plan Step AW) on a rented machine.
# Run as root:  nohup bash /root/job/airsim_x500_build.sh > /root/job/build.log 2>&1 &
# Inputs in /root/job: ue427.tar.gz (+ ue427.ok once the upload is complete), airsim_v1.8.1_x500_frame.patch.
# Output: /root/job/out/Blocks_x500.tar.gz, then /root/job/ALL_DONE. Each stage leaves done.<name>, so a rerun resumes.
J=/root/job; W=/home/ue; mkdir -p $J/out
( while kill -0 $$ 2>/dev/null; do touch $J/heartbeat; sleep 240; done ) &
rm -f $J/FAILED
stage(){ [ -f $J/done.$1 ] && return 0; echo "== $1 start $(date -u +%FT%TZ)"
  if "${@:2}"; then touch $J/done.$1; echo "== $1 ok $(date -u +%FT%TZ)"; else echo "== $1 FAILED $(date -u +%FT%TZ)"; touch $J/FAILED; exit 1; fi; }
asue(){ sudo -u ue env HOME=/home/ue USER=ue PATH=/home/ue/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin bash -c "cd /home/ue && $1"; }

deps(){ export DEBIAN_FRONTEND=noninteractive
  apt-get update -q && apt-get install -y -q sudo git curl wget rsync unzip build-essential python3 lsb-release \
    software-properties-common xdg-user-dirs shared-mime-info tzdata cmake pv || return 1
  id ue >/dev/null 2>&1 || useradd -m -s /bin/bash ue
  echo 'ue ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/ue
  # the container sees all host cores (nproc) but is given about 32 and 63 GB: cap every build tool at NJ jobs
  NJ=${NJ:-30}; mkdir -p $W/bin "$W/.config/Unreal Engine/UnrealBuildTool"
  printf '#!/bin/sh\necho %s\n' $NJ > $W/bin/nproc; chmod +x $W/bin/nproc
  cat > "$W/.config/Unreal Engine/UnrealBuildTool/BuildConfiguration.xml" <<XML
<?xml version="1.0" encoding="utf-8" ?>
<Configuration xmlns="https://www.unrealengine.com/BuildConfiguration">
  <BuildConfiguration><MaxParallelActions>$NJ</MaxParallelActions></BuildConfiguration>
  <ParallelExecutor><MaxProcessorCount>$NJ</MaxProcessorCount></ParallelExecutor>
</Configuration>
XML
  chown -R ue:ue $W/bin $W/.config; }
ue_unpack(){ until [ -f $J/ue427.ok ]; do sleep 20; done
  mkdir -p $W/UE && tar xzf $J/ue427.tar.gz -C $W/UE --strip-components=1 && chown -R ue:ue $W/UE && rm -f $J/ue427.tar.gz; }
ue_setup(){ asue "cd ~/UE && ./Setup.sh && ./GenerateProjectFiles.sh"; }
ue_make(){ asue "cd ~/UE && make CrashReportClient-Linux-Shipping ShaderCompileWorker UnrealPak UE4Editor"; }
airsim_src(){ rm -rf $W/AirSim
  asue "cd ~ && git clone --depth 1 -b v1.8.1 https://github.com/microsoft/AirSim.git" || return 1
  cp $J/airsim_v1.8.1_x500_frame.patch $W/x500.patch; chown ue:ue $W/x500.patch
  asue "cd ~/AirSim && if patch -p1 --binary --dry-run < ~/x500.patch >/dev/null; then patch -p1 --binary < ~/x500.patch; else sed 's/\r\$//' ~/x500.patch > ~/x500_lf.patch && patch -p1 < ~/x500_lf.patch; fi" || return 1
  grep -q setupFrameX500 $W/AirSim/AirLib/include/vehicles/multirotor/MultiRotorParams.hpp &&
  grep -q '"X500"' $W/AirSim/AirLib/include/vehicles/multirotor/firmwares/mavlink/Px4MultiRotorParams.hpp; }
airsim_build(){ asue "cd ~/AirSim && ./setup.sh && ./build.sh"; }
ue_fix(){ # head of the engine's 4.27 branch: TypeHash.h uses uint64_t without <cstdint>; the packaged (monolithic) game does not compile
  F=$W/UE/Engine/Source/Runtime/Core/Public/Templates/TypeHash.h
  grep -q '<cstdint>' $F || { cp -p $F $J/TypeHash.h.orig; sed -i '0,/^#include/s//#include <cstdint>\n#include/' $F; touch -r $J/TypeHash.h.orig $F; chown ue:ue $F; }; }
package(){ ue_fix; asue "cd ~/UE && Engine/Build/BatchFiles/RunUAT.sh BuildCookRun -project=\$HOME/AirSim/Unreal/Environments/Blocks/Blocks.uproject \
    -nop4 -build -cook -compressed -pak -allmaps -stage -archive -archivedirectory=\$HOME/pkg -clientconfig=Development \
    -utf8output -platform=Linux -targetplatform=Linux -unattended"; }
pack(){ cd $W/pkg && ls && tar czf $J/out/Blocks_x500.tar.gz LinuxNoEditor && (cd $J/out && md5sum Blocks_x500.tar.gz > Blocks_x500.md5 && ls -l); }

stage deps deps; stage ue_unpack ue_unpack; stage ue_setup ue_setup; stage ue_make ue_make
stage airsim_src airsim_src; stage airsim_build airsim_build; stage package package; stage pack pack
touch $J/ALL_DONE; echo "ALL_DONE $(date -u +%FT%TZ)"
