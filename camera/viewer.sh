#!/bin/sh
# Start/stop the live browser view in the background:  ./viewer.sh start|stop|status|log
cd "$(dirname "$0")"
PIDF=/tmp/sewing_live_view.pid
LOG=/tmp/sewing_live_view.log
stop() { [ -f $PIDF ] && kill "$(cat $PIDF)" 2>/dev/null; rm -f $PIDF; }
case "$1" in
  start) stop; sleep 1
         shift; setsid nohup .venv/bin/python live_view.py "$@" > $LOG 2>&1 < /dev/null &
         echo $! > $PIDF; echo "started (pid $(cat $PIDF)); open http://$(hostname).local:8080" ;;
  stop) stop; echo stopped ;;
  status) [ -f $PIDF ] && kill -0 "$(cat $PIDF)" 2>/dev/null && echo running || echo "not running" ;;
  log) tail -n 30 $LOG ;;
  *) echo "usage: $0 start|stop|status|log" ;;
esac
