$ErrorActionPreference = 'Stop'

$envDir = 'C:\Users\samso\miniconda3\envs\pusht'
$env:PATH = "$envDir\Library\bin;$envDir\Scripts;$envDir;$env:PATH"
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$python = Join-Path $envDir 'python.exe'
$trainer = 'D:\squamson\Masters\CS5180\pushT\sac\train_sac.py'
$experimentRoot = 'D:\squamson\Masters\CS5180\pushT\sac\experiments'
$queueLog = Join-Path $experimentRoot 'sac_mlp_stack_comparison_restart_queue.log'

$active = @{}
$active[[int]10696] = [PSCustomObject]@{
    Name = 'sac_mlp_stack1_narrow_wide_h300_seed301_restart'
    RunDir = Join-Path $experimentRoot 'sac_mlp_stack1_narrow_wide_h300_seed301_restart'
}
$active[[int]9584] = [PSCustomObject]@{
    Name = 'sac_mlp_stack4_narrow_wide_h300_seed301_restart'
    RunDir = Join-Path $experimentRoot 'sac_mlp_stack4_narrow_wide_h300_seed301_restart'
}

$queue = [System.Collections.Generic.Queue[object]]::new()
foreach ($job in @(
    @{ FrameStack = 1; Seed = 302 },
    @{ FrameStack = 4; Seed = 302 },
    @{ FrameStack = 1; Seed = 303 },
    @{ FrameStack = 4; Seed = 303 }
)) {
    $queue.Enqueue($job)
}

function Write-QueueLog([string]$Message) {
    Add-Content -LiteralPath $queueLog -Value ("{0:o} {1}" -f (Get-Date), $Message)
}

function Start-QueuedRun([int]$FrameStack, [int]$Seed) {
    $name = "sac_mlp_stack${FrameStack}_narrow_wide_h300_seed${Seed}_restart"
    $runDir = Join-Path $experimentRoot $name
    if (Test-Path -LiteralPath $runDir) {
        throw "Refusing to overwrite existing run directory: $runDir"
    }
    New-Item -ItemType Directory -Path $runDir -Force | Out-Null
    $taskArgs = @(
        '-u', '-B', $trainer, '--run-dir', $runDir, '--seed', [string]$Seed,
        '--total-steps', '500000', '--replay-capacity', '500000',
        '--batch-size', '256', '--learning-starts', '2000', '--random-steps', '5000',
        '--updates-per-step', '1', '--eval-interval', '50000', '--eval-episodes', '50',
        '--trajectory-interval', '0', '--frame-stack', [string]$FrameStack,
        '--observation', 'state', '--observation-mode', 'world_block_sincos',
        '--agent-start-mode', 'block_perimeter', '--agent-start-clearance', '5',
        '--min-speed', '25', '--block-shape', 'rectangle',
        '--push-point-observation', 'false', '--push-point-reward', 'false',
        '--max-distance', '50', '--min-distance', '30', '--max-angle', '30', '--min-angle', '15',
        '--max-episode-steps', '300', '--success-gated-curriculum',
        '--wide-min-distance', '30', '--wide-max-distance', '80',
        '--wide-min-angle', '15', '--wide-max-angle', '60',
        '--wide-agent-start-clearance', '10', '--stage-success-threshold', '0.7',
        '--fixed-eval-seed', '800000', '--final-eval-episodes', '300',
        '--contact-bonus', '0.1', '--agent-object-proximity-weight', '0',
        '--agent-object-approach-progress-weight', '0'
    )
    $process = Start-Process -FilePath $python -ArgumentList $taskArgs `
        -WorkingDirectory 'D:\squamson\Masters\CS5180\pushT\sac' `
        -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $runDir 'stdout.log') `
        -RedirectStandardError (Join-Path $runDir 'stderr.log') -PassThru
    $active[[int]$process.Id] = [PSCustomObject]@{ Name = $name; RunDir = $runDir }
    Write-QueueLog "START $name pid=$($process.Id) frame_stack=$FrameStack seed=$Seed"
}

Write-QueueLog 'QUEUE_STARTED; maximum active SAC runs=2'
while ($active.Count -gt 0 -or $queue.Count -gt 0) {
    foreach ($processId in @($active.Keys)) {
        $process = Get-Process -Id $processId -ErrorAction SilentlyContinue
        if ($process -and $process.Path -eq $python) {
            continue
        }
        $job = $active[[int]$processId]
        if (Test-Path -LiteralPath (Join-Path $job.RunDir 'final.pt')) {
            Write-QueueLog "COMPLETE $($job.Name) pid=$processId"
            $active.Remove([int]$processId)
        }
        else {
            Write-QueueLog "STOPPED_WITHOUT_FINAL $($job.Name) pid=$processId; queue paused"
            exit 2
        }
    }

    while ($active.Count -lt 2 -and $queue.Count -gt 0) {
        $job = $queue.Dequeue()
        Start-QueuedRun -FrameStack $job.FrameStack -Seed $job.Seed
    }
    if ($active.Count -gt 0 -or $queue.Count -gt 0) {
        Start-Sleep -Seconds 20
    }
}

Write-QueueLog 'ALL_RUNS_COMPLETE'
