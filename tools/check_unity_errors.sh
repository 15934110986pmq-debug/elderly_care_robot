#!/bin/bash
# Quick check: grep latest errors from Unity Editor.log
LOGFILE="C:/Users/darcy/AppData/Local/Unity/Editor/Editor.log"
echo "=== Unity Editor Errors (last 15) ===" 
grep -i "error CS\|Failed to import\|Exception:" "$LOGFILE" 2>/dev/null | tail -15
echo "=== Compilation results ==="
grep "Compilation finished\|Refresh completed\|Scripts compiled" "$LOGFILE" 2>/dev/null | tail -3
echo "=== Last 5 log lines ==="
tail -5 "$LOGFILE" 2>/dev/null
