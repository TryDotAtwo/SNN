param(
    [Parameter(Mandatory = $true)] [string] $ResultsFolder,
    [string] $SpikTag,
    [switch] $UseEager,
    [switch] $Preview
)
$ErrorActionPreference = 'Stop'
$ResultsFolder = (Resolve-Path -LiteralPath $ResultsFolder).Path
$raw = Join-Path $ResultsFolder 'results'
$modes = @('random', 'readout', 'full')
$families = @('SNN', 'FiTS', 'SpikCommander')
$expectedPanel = $null
$result = foreach ($family in $families) {
    foreach ($mode in $modes) {
        $cacheSeconds = 0
        $gateUpdates = 0
        $testProduction = $null
        switch ($family) {
            'SNN' {
                $tag = "$mode-s1"
                $inferencePath = "infer-ours-$mode"
                $shape = 'inside_cross_sched_p4r023'
                $backend = 'native-async CUDA'
                $precision = 'FP16 weights, mixed states'
                $head = 199620
                $productionTest = Import-Csv -LiteralPath (Join-Path $raw "infer-ours-all-$mode/benchmark.csv")
                if ($productionTest.samples -ne '2264') { throw "Incomplete native test for $mode" }
                $testProduction = [double] $productionTest.accuracy
            }
            'FiTS' {
                $tag = "fits-$mode-s1"
                $inferencePath = "infer-fits-$mode"
                $shape = '128+1059712'
                $backend = 'native CUDA'
                $precision = 'FP16 dense, FP32 cell'
                $head = 21194260
            }
            'SpikCommander' {
                $tag = "$SpikTag-$mode-s1"
                $inferencePath = "infer-$SpikTag-$mode" + $(if ($UseEager) { '-eager' } else { '' })
                $shape = ''
                $head = 0
            }
        }
        $benchmark = Join-Path $raw "$inferencePath/benchmark.csv"
        if (!(Test-Path -LiteralPath $benchmark -PathType Leaf)) {
            if ($Preview) { continue }
            throw "Missing benchmark for $family/$mode ($benchmark)"
        }
        $bench = Import-Csv -LiteralPath $benchmark
        if ($bench.samples -ne '512' -or $bench.warmup -ne '32' -or $bench.batch -ne '1' -or
            $bench.neurons -ne '1059840' -or $bench.seed -ne '1' -or $bench.ticks -ne '100') {
            throw "Benchmark protocol mismatch for $family/$mode"
        }
        $ids = @((Import-Csv -LiteralPath (Join-Path $raw "$inferencePath/benchmark_examples.csv")).test_index)
        if ($ids.Count -ne 512 -or @($ids | Sort-Object -Unique).Count -ne 512) { throw "Invalid timing panel $family/$mode" }
        $panel = $ids -join ','
        if ($null -eq $expectedPanel) { $expectedPanel = $panel }
        if ($panel -cne $expectedPanel) { throw "Timing panel differs for $family/$mode" }
        $epochFile = Join-Path $raw "$tag/epochs.csv"
        $epochs = Import-Csv -LiteralPath $epochFile
        $completed = @($epochs | Where-Object phase -eq 'train').Count
        if ($completed -ne $(if ($mode -eq 'random') { 0 } else { 12 })) { throw "Unexpected epoch count for $family/$mode" }
        if ($family -eq 'SpikCommander') {
            $log = Get-Content -LiteralPath (Join-Path $raw "$tag.log")
            $desc = $log | Select-String '^width=(\d+) hidden=(\d+) depth=(\d+).* parameters=(\d+)' | Select-Object -First 1
            if (!$desc) { throw "Missing SpikCommander shape or parameter count in $tag.log" }
            $fields = $desc.Matches.Groups
            $head = 20 * [int] $fields[1].Value
            $shape = "D$($fields[1].Value)/H$($fields[2].Value)/L$($fields[3].Value)"
            $parameters = [int] $fields[4].Value
            $test = $epochs | Where-Object phase -eq 'test'
            $bestEpoch = [int] $test.epoch
            $validationAccuracy = [double] ($epochs | Where-Object { $_.phase -eq 'validation' -and $_.epoch -eq $test.epoch }).accuracy
            $trainSeconds = [double] (($epochs | Where-Object phase -eq 'train' | Measure-Object -Property seconds -Sum).Sum)
            $cache = $log | Select-String '^readout_feature_cache_seconds=([0-9.]+)' | Select-Object -First 1
            if ($cache) { $cacheSeconds = [double] $cache.Matches.Groups[1].Value }
            $testCount = [int] $test.samples
            $testTrainer = [double] $test.accuracy
            $timedLog = Get-Content -LiteralPath (Join-Path $raw "$inferencePath.log")
            $official = $timedLog | Select-String '^test,0,2264,[^,]+,([0-9.]+),' | Select-Object -First 1
            if (!$official) { throw "Missing full CUDA benchmark test pass in $inferencePath" }
            $testProduction = [double] $official.Matches.Groups[1].Value
            $backend = $bench.backend
            $precision = $bench.precision
            $tickUpdates = [int] $bench.tick_updates_per_example
            $gateUpdates = [int] $bench.once_per_clip_updates_per_example
        } else {
            $summary = Get-Content -LiteralPath (Join-Path $raw "$tag/summary.txt") -Raw | ConvertFrom-StringData
            $parameters = [int] $summary.parameters
            $bestEpoch = [int] $summary.best_epoch
            $validationAccuracy = [double] $summary.best_validation_accuracy
            $trainSeconds = [double] $summary.training_seconds
            $testCount = [int] $summary.test_samples
            $testTrainer = [double] $summary.test_accuracy
            if ($null -eq $testProduction) { $testProduction = $testTrainer }
            $tickUpdates = [int] $bench.neuron_updates_per_example
        }
        if ($testCount -ne 2264) { throw "Wrong official test count for $family/$mode" }
        [pscustomobject] [ordered] @{
            family = $family
            shape = $shape
            mode = $mode
            seed = [int] $bench.seed
            neurons = [int] $bench.neurons
            parameters = $parameters
            trainable_parameters = switch ($mode) { 'random' { 0 } 'readout' { $head } 'full' { $parameters } }
            epochs = $completed
            best_epoch = $bestEpoch
            validation_accuracy_pct = [Math]::Round(100 * $validationAccuracy, 6)
            test_n = $testCount
            test_accuracy_trainer_pct = [Math]::Round(100 * $testTrainer, 6)
            test_accuracy_inference_pct = [Math]::Round(100 * $testProduction, 6)
            training_seconds = $trainSeconds
            readout_cache_seconds = $cacheSeconds
            inference_backend = $backend
            inference_precision = $precision
            timed_n = [int] $bench.samples
            warmup_n = [int] $bench.warmup
            inference_batch = [int] $bench.batch
            p50_ms = [double] $bench.wall_ms_p50
            p95_ms = [double] $bench.wall_ms_p95
            clips_per_s = [double] $bench.examples_per_second
            tick_updates_per_clip = $tickUpdates
            gate_updates_per_clip = $gateUpdates
            neuron_updates_per_s = [double] $bench.end_to_end_neuron_updates_per_second
        }
    }
}
if (!$Preview) {
    if ($result.Count -ne 9) { throw 'The matched comparison must contain nine rows' }
    $result | Export-Csv -LiteralPath (Join-Path $ResultsFolder 'comparison.csv') -Encoding utf8 -NoTypeInformation
}
$result | Format-Table family, mode, test_accuracy_inference_pct, p50_ms, p95_ms, clips_per_s
