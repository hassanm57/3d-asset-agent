#!/usr/bin/env bash
# Run a worker module on the GPU PC detached from SSH (survives Wi-Fi drops), logging to a file.
#   tools/gpujob.sh start <name> <module> [args...]   e.g. tools/gpujob.sh start shape worker.gen_shape outputs\\x
#   tools/gpujob.sh log <name> [lines]                tail the job's log
#   tools/gpujob.sh running                           list python processes on the GPU PC
# Processes started over Windows OpenSSH die with the session; Win32_Process.Create escapes that.
set -euo pipefail
cmd=$1; shift
case "$cmd" in
  start)
    name=$1; shift
    line="cmd /c set PYTHONUTF8=1&& cd /d C:\\Users\\dell\\t3d&& .venv\\Scripts\\python.exe -u -m $* > logs\\$name.log 2>&1"
    ssh gpubox "if not exist C:\\Users\\dell\\t3d\\logs mkdir C:\\Users\\dell\\t3d\\logs" 2>/dev/null
    ssh gpubox "powershell -NoProfile -Command \"\$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine='$line'; CurrentDirectory='C:\\Users\\dell\\t3d'}; 'pid ' + \$r.ProcessId + ' rc ' + \$r.ReturnValue\"" 2>&1 | grep -v '^\*\*'
    ;;
  log)
    ssh gpubox "powershell -NoProfile -Command \"Get-Content C:\\Users\\dell\\t3d\\logs\\$1.log -Tail ${2:-30}\"" 2>&1 | grep -v '^\*\*'
    ;;
  running)
    ssh gpubox "tasklist /fi \"imagename eq python.exe\"" 2>&1 | grep -v '^\*\*'
    ;;
esac
