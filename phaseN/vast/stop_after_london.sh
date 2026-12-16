#!/bin/bash
# stop_after_london.sh <process group of b7k_step.sh> (Step AT, 24 Nov): on the first pair of machines, stop
# b7k_step.sh once London is complete (the other two cities run on the second pair), then set ALL_DONE.
# Run with setsid so it is outside the job's group.
G=$1
[ "$(ps -o args= -p "$G")" = "bash b7k_step.sh" ] || { echo "group $G is not b7k_step.sh" >> /root/job/stop.log; exit 1; }
echo "$(date -u) waiting; job group $G" >> /root/job/stop.log
while ! grep -q "london done" /root/job/runk.log; do sleep 15; done
kill -- -"$G"
sleep 5
touch /root/job/ALL_DONE
echo "$(date -u) stopped after London; ALL_DONE set" >> /root/job/stop.log
