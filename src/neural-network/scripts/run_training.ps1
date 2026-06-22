<#
.SYNOPSIS
    Launch unified dataset training.

.DESCRIPTION
    Runs train.py from the neural-network root so relative paths
    (data/unified, config/, experiments/) all resolve correctly.

.PARAMETER Epochs
    Number of training epochs. Default: 50.

.PARAMETER Batch
    Batch size. Default: 8. Reduce to 4 if GPU OOM.

.PARAMETER Resume
    Path to a checkpoint .pt file to resume from (optional).

.PARAMETER SaveDir
    Output directory for checkpoints. Default: experiments/unified_v1.

.EXAMPLE
    # First run
    .\scripts\run_training.ps1

    # Resume after interruption
    .\scripts\run_training.ps1 -Resume experiments/unified_v1/epoch_20.pt

    # Smaller batch for low VRAM
    .\scripts\run_training.ps1 -Batch 4

    # Quick smoke-test (2 batches per epoch)
    .\scripts\run_training.ps1 -Epochs 2 -SaveDir experiments/smoke
#>

param(
    [int]    $Epochs  = 50,
    [int]    $Batch   = 4,
    [string] $Resume  = "",
    [string] $SaveDir = "experiments/unified_v1"
)

$ErrorActionPreference = "Stop"
$NN  = $PSScriptRoot | Split-Path -Parent          # src/neural-network/
$PY  = "$NN\.venv\Scripts\python.exe"

if (-not (Test-Path $PY)) {
    Write-Error "venv not found at $PY. Run: python -m venv .venv && .venv\Scripts\pip install -r requirements.txt"
    exit 1
}

$DataRoot = "$NN\data\unified"
if (-not (Test-Path $DataRoot)) {
    Write-Error "Unified dataset not found at $DataRoot. Run build_unified_dataset.py first."
    exit 1
}

# Count training images for a quick sanity check
$TrainCount = (Get-ChildItem "$DataRoot\images\train" -File -ErrorAction SilentlyContinue).Count
Write-Host "Unified dataset: $TrainCount training images found."

Push-Location $NN
try {
    $trainArgs = @(
        "train.py",
        "--cfg",       "config/yolov8_sidewalk.yaml",
        "--data_root", "data/unified",
        "--epochs",    $Epochs,
        "--batch",     $Batch,
        "--imgsz",     640,
        "--lr",        0.001,
        "--device",    "cuda:0",
        "--save_dir",  $SaveDir
    )

    if ($Resume -ne "") {
        if (-not (Test-Path $Resume)) {
            Write-Error "Resume checkpoint not found: $Resume"
            exit 1
        }
        $trainArgs += @("--resume", $Resume)
        Write-Host "Resuming from: $Resume"
    }

    Write-Host "Starting training: epochs=$Epochs batch=$Batch save=$SaveDir"
    Write-Host "Command: python $($trainArgs -join ' ')"
    Write-Host ""

    & $PY @trainArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    # Quick val pass on best.pt after training
    $BestPt = "$SaveDir\best.pt"
    if (Test-Path $BestPt) {
        Write-Host ""
        Write-Host "Running validation on best.pt ..."
        & $PY val.py `
            --cfg       "config/yolov8_sidewalk.yaml" `
            --data_root "data/unified" `
            --weights   $BestPt `
            --device    "cuda:0"
    }
} finally {
    Pop-Location
}
