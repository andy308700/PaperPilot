param([ValidateSet('start','stop','status')][string]$Action = 'status')
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$stateFile = Join-Path $projectRoot 'data/local-services.json'
$logsDir = Join-Path $projectRoot 'data/logs'
$owned = @()
if (Test-Path -LiteralPath $stateFile) {
    $decoded = Get-Content -LiteralPath $stateFile -Raw | ConvertFrom-Json
    foreach ($record in $decoded) { $owned += $record }
}

function Get-OwnedRoot($entry) {
    $process = Get-Process -Id $entry.pid -ErrorAction SilentlyContinue
    if (-not $process) { return $null }
    $details = Get-CimInstance Win32_Process -Filter "ProcessId = $($entry.pid)"
    if ($process.StartTime.ToUniversalTime().Ticks.ToString() -ne $entry.startedUtcTicks -or
        -not $details.CommandLine -or $details.CommandLine.IndexOf($entry.marker,[StringComparison]::OrdinalIgnoreCase) -lt 0) {
        throw "进程身份发生变化，未操作 PID $($entry.pid)。"
    }
    return $details
}
function Save-Owned { ConvertTo-Json -InputObject @($script:owned) -Depth 4 | Set-Content -LiteralPath $stateFile -Encoding utf8 }

if ($Action -eq 'stop') {
    foreach ($entry in $owned) {
        if (-not (Get-OwnedRoot $entry)) { continue }
        $all = @(Get-CimInstance Win32_Process)
        $tree = @([int]$entry.pid); $frontier = @([int]$entry.pid)
        while ($frontier.Count) {
            $next = @($all | Where-Object { $_.ParentProcessId -in $frontier -and $_.ProcessId -notin $tree } | ForEach-Object { [int]$_.ProcessId })
            $tree += $next; $frontier = $next
        }
        [array]::Reverse($tree)
        foreach ($processId in $tree) { Stop-Process -Id $processId -ErrorAction SilentlyContinue }
        Write-Output "已关闭 $($entry.name)。"
    }
    $owned = @(); Save-Owned
    Write-Output 'PaperPilot 已关闭；RAGFlow/Docker 保持原状态。'
    exit
}
if ($Action -eq 'status') {
    foreach ($entry in $owned) {
        $alive = [bool](Get-OwnedRoot $entry)
        Write-Output "$($entry.name): $(if ($alive) { '运行中' } else { '已停止' }) (启动进程 $($entry.pid))"
    }
    if (-not $owned.Count) { Write-Output '没有本脚本管理的 PaperPilot 服务。' }
    try { $health = Invoke-RestMethod 'http://localhost:8080/api/v1/system/healthz' -TimeoutSec 3; Write-Output "RAGFlow: $($health.status)" }
    catch { Write-Output 'RAGFlow: 未连接' }
    exit
}

$python = Join-Path $projectRoot '.venv/Scripts/python.exe'
$vite = Join-Path $projectRoot 'frontend/node_modules/vite/bin/vite.js'
if (-not (Test-Path -LiteralPath $python) -or -not (Test-Path -LiteralPath $vite)) { throw '请先按 README 安装后端和前端依赖。' }
if (-not (Test-Path -LiteralPath (Join-Path $projectRoot 'frontend/dist/index.html'))) { throw '请先在 frontend 目录运行 npm run build。' }
$health = Invoke-RestMethod 'http://localhost:8080/api/v1/system/healthz' -TimeoutSec 5
if ($health.status -ne 'ok') { throw '请先启动 RAGFlow 并确认健康状态。' }
New-Item -ItemType Directory -Path $logsDir -Force | Out-Null
$node = (Get-Command node.exe).Source
$definitions = @(
    @{ name='api'; exe=$python; args=@('-m','uvicorn','app.main:app','--host','127.0.0.1','--port','8000'); marker='app.main:app'; port=8000 },
    @{ name='worker'; exe=$python; args=@('-m','app.worker'); marker='app.worker'; port=0 },
    @{ name='web'; exe=$node; args=@(('"'+$vite+'"'),'preview',('"'+(Join-Path $projectRoot 'frontend')+'"'),'--host','127.0.0.1','--port','5173','--strictPort'); marker=$vite; port=5173 }
)
foreach ($def in $definitions) {
    $existing = @($owned | Where-Object { $_.name -eq $def.name })
    if ($existing.Count -and (Get-OwnedRoot $existing[0])) { Write-Output "$($def.name) 已运行，未重复启动。"; continue }
    if ($def.port -and (Get-NetTCPConnection -LocalPort $def.port -State Listen -ErrorAction SilentlyContinue)) { throw "端口 $($def.port) 已被占用；请先关闭已有服务。" }
    if ($def.name -eq 'worker') {
        $manual = @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -and $_.CommandLine.Contains($python) -and $_.CommandLine.Contains('app.worker') })
        if ($manual.Count) { throw '已有手工启动的 worker，请先关闭它再使用此脚本。' }
    }
    $stdout = Join-Path $logsDir ($def.name+'.out.log'); $stderr = Join-Path $logsDir ($def.name+'.err.log')
    $process = Start-Process -FilePath $def.exe -ArgumentList $def.args -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    $owned = @($owned | Where-Object { $_.name -ne $def.name })
    $owned += [pscustomobject]@{ name=$def.name; pid=$process.Id; startedUtcTicks=$process.StartTime.ToUniversalTime().Ticks.ToString(); marker=$def.marker }
    Save-Owned
    Write-Output "已启动 $($def.name)，日志：$stderr"
}
Write-Output '界面 http://localhost:5173 ；API http://localhost:8000/docs'
