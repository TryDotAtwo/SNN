param(
    [string] $ResultsFolder = 'results/shd/leak_vast_63878452',
    [ValidateRange(1, 3)] [int] $Seed = 1
)
$ErrorActionPreference = 'Stop'
$ResultsFolder = (Resolve-Path -LiteralPath $ResultsFolder).Path
$raw = Join-Path $ResultsFolder 'results'
$thresholdCount = 13248
$weightsBeforeThresholds = 3591108
$thresholdBytes = $thresholdCount * 4
$thresholdHash = ((Get-Content -LiteralPath (Join-Path $raw 'frozen-thresholds.SHA256')) -split '  ')[0]
$trainingModes = @('fixed', 'shared', 'constant')
$storageModes = $trainingModes + 'registers'
$seeds = @($Seed)

$quality = [Collections.Generic.List[object]]::new()
$inference = [Collections.Generic.List[object]]::new()
$learning = [Collections.Generic.List[object]]::new()
$officialPanel = $null
foreach ($seed in $seeds) {
    $archive = Join-Path $ResultsFolder "snn-shd-leak-s$seed.tar.gz"
    $expectedHash = ((Get-Content -LiteralPath "$archive.SHA256") -split '  ')[0]
    if (!(Test-Path -LiteralPath $archive) -or $expectedHash -cnotmatch '^[a-f0-9]{64}$') {
        throw "Missing archive or receipt from the verified transfer for seed $seed"
    }
    $deviceReport = Join-Path $raw "device-s$seed.csv"
    if (!(Test-Path -LiteralPath $deviceReport)) { $deviceReport = Join-Path $raw 'device.csv' }
    $device = Import-Csv -LiteralPath $deviceReport | Select-Object -First 1
    if ($device.name.Trim() -ne 'NVIDIA GeForce RTX 3070' -or !$device.uuid) {
        throw "Unexpected GPU for seed $seed"
    }
    foreach ($mode in $trainingModes) {
        $dir = Join-Path $raw "learn-s$seed-$mode"
        $summary = Get-Content -Raw -LiteralPath (Join-Path $dir 'summary.txt') | ConvertFrom-StringData
        $epochs = @(Import-Csv -LiteralPath (Join-Path $dir 'epochs.csv'))
        $val = @($epochs | Where-Object phase -eq 'validation')
        $train = @($epochs | Where-Object phase -eq 'train')
        if ($summary.seed -ne "$seed" -or $summary.epochs -ne '20' -or $summary.batch -ne '16' -or
            $summary.lr -ne '0.0001' -or $epochs.Count -ne 40 -or $train.Count -ne 20 -or $val.Count -ne 20 -or
            ($train.epoch -join ',') -cne ((1..20) -join ',') -or ($val.epoch -join ',') -cne ((1..20) -join ',') -or
            @($train | Where-Object samples -ne '7340').Count -or @($val | Where-Object samples -ne '816').Count) {
            throw "Unexpected training protocol in $dir"
        }
        $best = $val | Where-Object epoch -eq $summary.best_epoch
        $max = $val | Sort-Object @{Expression={ [double] $_.accuracy };Descending=$true}, @{Expression={ [double] $_.loss }} |
            Select-Object -First 1
        if (!$best -or $best.accuracy -ne $max.accuracy -or [double] $best.loss -gt (1e-8 + [double] $max.loss) -or
            $summary.best_validation_accuracy -ne $best.accuracy) {
            throw "Validation did not select the reported checkpoint in $dir"
        }
        foreach ($epoch in $epochs) {
            if (![double]::IsFinite([double] $epoch.loss) -or !([double] $epoch.accuracy -ge 0 -and [double] $epoch.accuracy -le 1)) {
                throw "Nonfinite epoch metrics in $dir"
            }
            $learning.Add([pscustomobject]@{
                seed = $seed
                mode = $mode
                phase = $epoch.phase
                epoch = [int] $epoch.epoch
                samples = [int] $epoch.samples
                accuracy_pct = [Math]::Round(100 * [double] $epoch.accuracy, 6)
                loss = [double] $epoch.loss
                seconds = [double] $epoch.seconds
            })
        }
        $leakCount = switch ($mode) { 'fixed' { 0 } 'shared' { 1 } 'constant' { $thresholdCount } }
        $weightPath = Join-Path $dir 'weights.f32le'
        $bytes = [IO.File]::ReadAllBytes($weightPath)
        if ($bytes.Length -ne 4 * ($weightsBeforeThresholds + $thresholdCount + $leakCount)) {
            throw "Wrong parameter count in $dir"
        }
        $thresholds = [byte[]]::new($thresholdBytes)
        [Buffer]::BlockCopy($bytes, $weightsBeforeThresholds * 4, $thresholds, 0, $thresholdBytes)
        $observedHash = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($thresholds)).ToLowerInvariant()
        if ($observedHash -cne $thresholdHash) { throw "Frozen thresholds changed in $dir" }
        $leaks = [single[]]::new($leakCount)
        [Buffer]::BlockCopy($bytes, 4 * ($weightsBeforeThresholds + $thresholdCount), $leaks, 0, 4 * $leakCount)
        $range = $leaks | Measure-Object -Minimum -Maximum
        $moved = @($leaks | Where-Object { $_ -ne 0.9130859375 }).Count
        if ($leakCount -and ($moved -eq 0 -or $range.Minimum -lt 0 -or $range.Maximum -gt 0.99951171875)) {
            throw "Invalid learned LEAK coefficients in $dir"
        }
        $benchDir = Join-Path $raw "official-s$seed-$mode"
        $bench = Import-Csv -LiteralPath (Join-Path $benchDir 'benchmark.csv')
        $expectedModel = if ($mode -eq 'constant') { 'full-leak-module-constant' } else { "full-leak-$mode" }
        $indices = @((Import-Csv -LiteralPath (Join-Path $benchDir 'benchmark_examples.csv')).test_index)
        if ($bench.model -ne $expectedModel -or $bench.warmup -ne '32' -or $bench.samples -ne '2264' -or
            $bench.seed -ne "$seed" -or $bench.neurons -ne '1059840' -or
            $bench.ticks -ne '100' -or $bench.batch -ne '1' -or $indices.Count -ne 2264 -or
            (($indices | ForEach-Object { [int] $_ } | Sort-Object -Unique) -join ',') -cne ((0..2263) -join ',')) {
            throw "Official test workload mismatch in $benchDir"
        }
        $key = $indices -join ','
        if ($null -eq $officialPanel) { $officialPanel = $key }
        if ($officialPanel -cne $key) { throw "Official test order differs in $benchDir" }
        $quality.Add([pscustomobject]@{
            seed = $seed
            mode = $mode
            gpu_uuid = $device.uuid
            leak_count = $leakCount
            changed_leaks = $moved
            min_leak = $range.Minimum
            max_leak = $range.Maximum
            best_epoch = [int] $best.epoch
            epoch12_validation_pct = [Math]::Round(100 * [double] $val[11].accuracy, 6)
            epoch12_validation_loss = [double] $val[11].loss
            epoch20_validation_pct = [Math]::Round(100 * [double] $val[19].accuracy, 6)
            epoch20_validation_loss = [double] $val[19].loss
            best_validation_pct = [Math]::Round(100 * [double] $best.accuracy, 6)
            best_validation_loss = [double] $best.loss
            test_correct = [int] [Math]::Round(2264 * [double] $bench.accuracy)
            test_accuracy_pct = [Math]::Round(100 * [double] $bench.accuracy, 6)
            test_loss = [double] $bench.loss
            training_seconds = [double] $summary.training_seconds
            frozen_thresholds_sha256 = $observedHash
            checkpoint_sha256 = (Get-FileHash -LiteralPath $weightPath -Algorithm SHA256).Hash.ToLowerInvariant()
        })
    }
    $timedPanel = (($officialPanel.Split(','))[0..511]) -join ','
    $rounds = @(1) + @(2..3 | Where-Object {
        @(Get-ChildItem -LiteralPath $raw -Directory -Filter "timing-r$_-s$seed-*").Count -gt 0
    })
    foreach ($mode in $storageModes) {
        foreach ($round in $rounds) {
            $dir = Join-Path $raw "timing-r$round-s$seed-$mode"
            $bench = Import-Csv -LiteralPath (Join-Path $dir 'benchmark.csv')
            $indices = @((Import-Csv -LiteralPath (Join-Path $dir 'benchmark_examples.csv')).test_index)
            $expectedModel = if ($mode -in @('constant','registers')) { "full-leak-module-$mode" } else { "full-leak-$mode" }
            if ($bench.model -ne $expectedModel -or $bench.seed -ne "$seed" -or $bench.samples -ne '512' -or
                $bench.warmup -ne '32' -or $bench.batch -ne '1' -or $bench.ticks -ne '100' -or
                $bench.neurons -ne '1059840' -or ($indices -join ',') -cne $timedPanel) {
                throw "Inference workload mismatch in $dir"
            }
            $inference.Add([pscustomobject]@{
                seed = $seed
                mode = $mode
                gpu_uuid = $device.uuid
                repeat = $round
                p50_ms = [double] $bench.wall_ms_p50
                p95_ms = [double] $bench.wall_ms_p95
                clips_per_second = [double] $bench.examples_per_second
                neuron_updates_per_second = [double] $bench.end_to_end_neuron_updates_per_second
            })
        }
    }
}
$originalCulture = [Threading.Thread]::CurrentThread.CurrentCulture
try {
    [Threading.Thread]::CurrentThread.CurrentCulture = [Globalization.CultureInfo]::InvariantCulture
    $learning | Export-Csv -LiteralPath (Join-Path $ResultsFolder 'learning.csv') -NoTypeInformation -Encoding utf8
    $quality | Export-Csv -LiteralPath (Join-Path $ResultsFolder 'quality.csv') -NoTypeInformation -Encoding utf8
    $inference | Export-Csv -LiteralPath (Join-Path $ResultsFolder 'inference.csv') -NoTypeInformation -Encoding utf8
} finally {
    [Threading.Thread]::CurrentThread.CurrentCulture = $originalCulture
}
$quality | Format-Table seed, mode, best_epoch, best_validation_pct, test_accuracy_pct, changed_leaks
foreach ($group in ($inference | Group-Object mode)) {
    $middle = [int] [Math]::Floor($group.Count / 2)
    $p50 = @($group.Group.p50_ms | Sort-Object)[$middle]
    $rate = @($group.Group.clips_per_second | Sort-Object)[$middle]
    Write-Host ("{0}, p50 {1:F6} ms, {2:F3} clips/s, n={3}" -f $group.Name,$p50,$rate,$group.Count)
}
