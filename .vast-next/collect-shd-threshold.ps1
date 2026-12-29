param([Parameter(Mandatory = $true)] [string] $ResultsFolder)
$ErrorActionPreference = 'Stop'
$ResultsFolder = (Resolve-Path -LiteralPath $ResultsFolder).Path
$raw = Join-Path $ResultsFolder 'results'
$seeds = @(1..3 | Where-Object { Test-Path -LiteralPath (Join-Path $raw "paired-s$_.ready") })
if (!$seeds.Count) { throw 'No complete paired threshold trials' }

$hosts = @{ 1 = 63944528; 2 = 63944528; 3 = 63952613 }
$quality = foreach ($seed in $seeds) {
    $training = @{}
    $manifest = Get-Content -LiteralPath (Join-Path $raw "paired-s$seed.SHA256")
    foreach ($mode in @('shared', 'module')) {
        $run = Join-Path $raw "paired-s$seed-$mode"
        $report = Get-Content -LiteralPath (Join-Path $run 'summary.txt') -Raw | ConvertFrom-StringData
        if ($report.seed -ne $seed -or $report.epochs -ne '12' -or $report.batch -ne '16' -or
            $report.train_samples -ne '7340' -or $report.validation_samples -ne '816' -or $report.test_samples -ne '2264') {
            throw "Protocol mismatch in seed $seed, mode $mode"
        }
        $count = if ($mode -eq 'shared') { 1 } else { 13248 }
        $expectedParameters = 3591108 + $count
        $checkpoint = Join-Path $run 'weights.f32le'
        $checkpointHash = (Get-FileHash -LiteralPath $checkpoint -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($manifest -cnotcontains "$checkpointHash  results/paired-s$seed-$mode/weights.f32le") {
            throw "Checkpoint hash mismatch in $run"
        }
        $weights = [IO.File]::ReadAllBytes($checkpoint)
        if ($weights.Length -ne $expectedParameters * 4) { throw "Unexpected checkpoint size in $run" }
        $thresholds = @(for ($i = 0; $i -lt $count; $i++) {
            [BitConverter]::ToSingle($weights, 4 * (3591108 + $i))
        })
        $measure = $thresholds | Measure-Object -Minimum -Maximum -Average
        $accuracy = [double] $report.test_accuracy
        $training[$mode] = $accuracy
        [pscustomobject] @{
            seed = $seed
            instance = $hosts[$seed]
            threshold_mode = $mode
            trainable_thresholds = $count
            fp32_thresholds_changed = @($thresholds | Where-Object { $_ -ne 1 }).Count
            minimum_threshold = $measure.Minimum
            mean_threshold = $measure.Average
            maximum_threshold = $measure.Maximum
            best_epoch = [int] $report.best_epoch
            validation_accuracy_pct = [Math]::Round(100 * [double] $report.best_validation_accuracy, 6)
            test_accuracy_pct = [Math]::Round(100 * $accuracy, 6)
            training_seconds = [double] $report.training_seconds
            checkpoint_sha256 = $checkpointHash
        }
    }
    Write-Host ("Seed {0}, module minus shared {1:+0.000;-0.000;0.000} pp" -f $seed,(100 * ($training.module - $training.shared)))
}
$inference = foreach ($seed in $seeds) {
    $modes = @('shared', 'constant', 'registers')
    if (Test-Path -LiteralPath (Join-Path $raw "timing-s$seed-fixed-1")) { $modes += 'fixed' }
    $panel = $null
    foreach ($mode in $modes) {
        $runs = @('1', '2', '3')
        if ($mode -ne 'fixed') { $runs += 'all' }
        foreach ($round in $runs) {
            $run = Join-Path $raw "timing-s$seed-$mode-$round"
            $bench = Import-Csv -LiteralPath (Join-Path $run 'benchmark.csv')
            $expectedSamples = if ($round -eq 'all') { 2264 } else { 512 }
            if ($bench.seed -ne $seed -or $bench.samples -ne $expectedSamples -or $bench.warmup -ne '32' -or
                $bench.batch -ne '1' -or $bench.ticks -ne '100' -or $bench.neurons -ne '1059840') {
                throw "Timing protocol mismatch in $run"
            }
            $expectedModel = switch ($mode) {
                'fixed' { 'full' }
                'shared' { 'full-threshold-shared' }
                default { "full-threshold-module-$mode" }
            }
            if ($bench.model -ne $expectedModel) { throw "Timing used unexpected model in $run" }
            $indices = @((Import-Csv -LiteralPath (Join-Path $run 'benchmark_examples.csv')).test_index)
            if ($indices.Count -ne $expectedSamples) { throw "Missing timing rows in $run" }
            $prefix = $indices[0..511] -join ','
            if ($null -eq $panel) { $panel = $prefix }
            if ($prefix -cne $panel) { throw "Timing panel differs in $run" }
            [pscustomobject] @{
                seed = $seed
                instance = $hosts[$seed]
                storage = $mode
                round = $round
                clips = $expectedSamples
                accuracy_pct = [Math]::Round(100 * [double] $bench.accuracy, 6)
                p50_ms = [double] $bench.wall_ms_p50
                p95_ms = [double] $bench.wall_ms_p95
                clips_per_s = [double] $bench.examples_per_second
                neuron_updates_per_s = [double] $bench.end_to_end_neuron_updates_per_second
            }
        }
    }
}
$quality | Export-Csv -LiteralPath (Join-Path $ResultsFolder 'quality.csv') -Encoding utf8 -NoTypeInformation
$inference | Export-Csv -LiteralPath (Join-Path $ResultsFolder 'inference.csv') -Encoding utf8 -NoTypeInformation
$quality | Format-Table seed, instance, threshold_mode, test_accuracy_pct, best_epoch, training_seconds
foreach ($seed in $seeds) {
    $trial = $inference | Where-Object { $_.seed -eq $seed -and $_.round -ne 'all' }
    foreach ($group in ($trial | Group-Object storage)) {
        $p50 = @($group.Group.p50_ms | Sort-Object)[1]
        $rate = @($group.Group.clips_per_s | Sort-Object)[1]
        Write-Host ("Seed {0}, instance {1}, {2}, median p50={3:F6}ms, throughput={4:F3} clips/s" -f `
            $seed,$hosts[$seed],$group.Name,$p50,$rate)
    }
}
