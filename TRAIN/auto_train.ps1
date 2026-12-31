# DK2 소총 모션을 순서대로 자동 학습합니다.
# 한 동작의 학습이 끝났을 때 Mean reward 가 기준(기본 0)보다 크면 다음 동작으로 넘어갑니다.
#
# 실행 (Isaac Lab 폴더에서):
#   powershell -ExecutionPolicy Bypass -File C:\Users\dream\Desktop\WARCRIME\TRAIN\auto_train.ps1
#
# 옵션:
#   -NumEnvs 4096         로봇 수
#   -MaxIterations 3000   동작 하나당 반복 횟수
#   -MinReward 10         이 값보다 커야 통과 (기본 0). 10초짜리 walk 용 값이고, 짧은 action 은 2 정도
#   -Retries 2            통과 못 하면 이어서 더 학습할 횟수
#   -Motions a,b          학습할 동작을 직접 지정 (-File 대신 -Command 로 실행하거나 아래 목록을 수정)
#   -All                  소총 외 동작까지 motions_g1 전부
#   -Resume               중간에 끊긴 동작을 마지막 체크포인트부터 이어서 학습
#   -Restart              이미 통과한 동작도 다시 학습

param(
    [string]$IsaacLab = (Get-Location).Path,
    [int]$NumEnvs = 2048,
    [int]$MaxIterations = 3000,
    [double]$MinReward = 0,
    [int]$Retries = 2,
    [string]$Device = "cuda:0",
    [string[]]$Motions = @(),
    [switch]$All,
    [switch]$Resume,
    [switch]$Restart
)

$ErrorActionPreference = "Continue"

# ---------------- 학습 순서(소총 동작만): 여기를 고치면 됨 (쉬운 것 -> 어려운 것) ----------------
$DefaultMotions = @(
    "walk/rifle/walk_forward_aim",
    "walk/rifle/walk_forward_weapon_low",
    "walk/rifle/walk_backward_aim",
    "walk/rifle/strafe_left_aim",
    "walk/rifle/strafe_right_aim",
    "walk/rifle/crouch_walk_forward",
    "walk/rifle/crouch_walk_backward",
    "action/door_open/rifle_door_open",
    "action/door_open/rifle_door_open_left",
    "action/door_open/rifle_door_open_right",
    "action/melee/melee_gun_strike",
    "action/door_kick/rifle_door_kick_front",
    "action/door_kick/rifle_door_kick_left",
    "action/door_kick/rifle_door_kick_right",
    "walk/rifle/sprint_forward"
)

$Train = $PSScriptRoot
$Launcher = Join-Path $Train "train_g1_dk2.py"
$MotionRoot = Join-Path $Train "motions_g1"
$LogDir = Join-Path $Train "auto_logs"
$ResultFile = Join-Path $Train "auto_results.csv"
$Bat = Join-Path $IsaacLab "isaaclab.bat"

if (-not (Test-Path -LiteralPath $Bat)) {
    Write-Host "isaaclab.bat 을 찾을 수 없습니다: $Bat" -ForegroundColor Red
    Write-Host "Isaac Lab 폴더에서 실행하거나 -IsaacLab 으로 폴더를 지정하세요."
    exit 1
}

if ($All) {
    $rootLength = (Get-Item -LiteralPath $MotionRoot).FullName.Length + 1
    $files = Get-ChildItem -LiteralPath $MotionRoot -Recurse -Filter *.npz
    $List = @($files | ForEach-Object { $_.FullName.Substring($rootLength).Replace("\", "/") -replace "\.npz$", "" } |
        Sort-Object { -not $_.StartsWith("walk/") }, { $_ })
} elseif ($Motions.Count -gt 0) {
    $List = $Motions
} else {
    $List = $DefaultMotions
}

# 몇 시간 돌린 뒤에 이름 오타로 멈추지 않게 먼저 확인
$missing = @($List | Where-Object { -not (Test-Path -LiteralPath (Join-Path $MotionRoot "$_.npz")) })
if ($missing.Count -gt 0) {
    Write-Host "모션 파일이 없습니다:" -ForegroundColor Red
    $missing | ForEach-Object { Write-Host "  $_" }
    exit 1
}

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$passed = @{}
if ((Test-Path -LiteralPath $ResultFile) -and -not $Restart) {
    Import-Csv -LiteralPath $ResultFile -Encoding UTF8 | Where-Object { $_.result -eq "pass" } |
        ForEach-Object { $passed[$_.motion] = $true }
}

# 파이썬 출력이 바로 나오고 한글이 깨지지 않게
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"
try { [Console]::OutputEncoding = New-Object System.Text.UTF8Encoding $false } catch { }

function Get-LatestRun([string]$Motion) {
    # 학습된 체크포인트(model_0 제외)가 있는 가장 최근 폴더와 그 반복 횟수
    $root = Join-Path $IsaacLab ("logs/rsl_rl/dk2_g1_" + $Motion.Replace("/", "_"))
    if (-not (Test-Path -LiteralPath $root)) { return $null }
    foreach ($dir in (Get-ChildItem -LiteralPath $root -Directory | Sort-Object Name -Descending)) {
        $last = 0
        foreach ($file in (Get-ChildItem -LiteralPath $dir.FullName -Filter "model_*.pt")) {
            if ($file.Name -match "^model_(\d+)\.pt$") { $last = [Math]::Max($last, [int]$Matches[1]) }
        }
        if ($last -gt 0) { return [pscustomobject]@{ Name = $dir.Name; Iteration = $last } }
    }
    return $null
}

function Invoke-Training([string]$Motion, [string]$ResumeRun, [int]$Iterations) {
    $options = @("-p", $Launcher, "--motion", $Motion, "--num_envs", "$NumEnvs",
        "--max_iterations", "$Iterations", "--device", $Device)
    if ($ResumeRun) { $options += @("--resume", "--load_run", $ResumeRun) }

    $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
    $logPath = Join-Path $LogDir ($Motion.Replace("/", "_") + "_$stamp.log")
    $writer = New-Object System.IO.StreamWriter($logPath, $false, (New-Object System.Text.UTF8Encoding $false))
    $writer.AutoFlush = $true
    $rewards = New-Object System.Collections.Generic.List[double]
    $state = @{ Finished = $false }
    try {
        & $Bat @options 2>&1 | ForEach-Object {
            $line = "$_"
            Write-Host $line
            $writer.WriteLine($line)
            if ($line -match "Mean reward:\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)") {
                $rewards.Add([double]::Parse($Matches[1], [Globalization.CultureInfo]::InvariantCulture))
            }
            # 학습이 끝까지 갔을 때만 나오는 줄
            if ($line -match "^Training time:") { $state.Finished = $true }
        }
    } finally {
        $writer.Close()
    }

    # 한 번 튄 값에 속지 않게 마지막 10번의 평균을 사용
    $mean = $null
    if ($rewards.Count -gt 0) {
        $mean = ($rewards | Select-Object -Last 10 | Measure-Object -Average).Average
    }
    return [pscustomobject]@{ Finished = $state.Finished; Reward = $mean; Log = $logPath }
}

function Save-Result([string]$Motion, $Reward, [string]$Result, [int]$Attempt) {
    [pscustomobject]@{
        time = Get-Date -Format "yyyy-MM-dd HH:mm:ss"; motion = $Motion; attempt = $Attempt
        mean_reward = $Reward; result = $Result
    } | Export-Csv -LiteralPath $ResultFile -Append -NoTypeInformation -Encoding UTF8
}

$index = 0
Push-Location -LiteralPath $IsaacLab  # 학습 기록이 항상 Isaac Lab 의 logs 폴더에 쌓이게
try {
    foreach ($motion in $List) {
        $index++
        if ($passed.ContainsKey($motion)) {
            Write-Host "[AUTO] ($index/$($List.Count)) $motion : 이미 통과함, 건너뜀" -ForegroundColor DarkGray
            continue
        }

        $ok = $false
        for ($attempt = 1; $attempt -le $Retries + 1; $attempt++) {
            $run = $null
            $iterations = $MaxIterations
            if ($attempt -gt 1) {
                $run = Get-LatestRun $motion
            } elseif ($Resume) {
                # 끊긴 학습은 남은 횟수만 더 함. 거의 끝났어도 점수를 재려고 최소 50회는 돌림
                $run = Get-LatestRun $motion
                if ($run) { $iterations = [Math]::Max(50, $MaxIterations - $run.Iteration) }
            }
            $runName = ""
            if ($run) { $runName = $run.Name }
            Write-Host ""
            Write-Host "[AUTO] ($index/$($List.Count)) $motion 학습 시작, 시도 $attempt" -ForegroundColor Cyan
            if ($run) {
                Write-Host "[AUTO] 이어서 학습: $runName 의 $($run.Iteration)회부터 $iterations 회 더" -ForegroundColor Cyan
            }

            $r = Invoke-Training $motion $runName $iterations
            if (-not $r.Finished -or $null -eq $r.Reward) {
                Save-Result $motion $r.Reward "error" $attempt
                Write-Host "[AUTO] 학습이 끝까지 가지 못했습니다. 로그: $($r.Log)" -ForegroundColor Red
                exit 1
            }

            $shown = "{0:F2}" -f $r.Reward
            if ($r.Reward -gt $MinReward) {
                Save-Result $motion $r.Reward "pass" $attempt
                Write-Host "[AUTO] 통과: $motion, Mean reward $shown > $MinReward" -ForegroundColor Green
                $ok = $true
                break
            }
            Save-Result $motion $r.Reward "low" $attempt
            Write-Host "[AUTO] 기준 미달: $motion, Mean reward $shown <= $MinReward" -ForegroundColor Yellow
        }

        if (-not $ok) {
            Write-Host "[AUTO] $motion 이 기준을 넘지 못해 멈춥니다." -ForegroundColor Red
            exit 1
        }
    }
    Write-Host ""
    Write-Host "[AUTO] 모든 학습이 끝났습니다. 결과: $ResultFile" -ForegroundColor Green
} finally {
    Pop-Location
}
