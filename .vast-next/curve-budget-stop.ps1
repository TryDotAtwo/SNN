$shdVastApiKey = $env:VAST_API_KEY
if (!$shdVastApiKey) {
    $shdKeyCandidates = @("$HOME/.config/vastai/vast_api_key","$HOME/.vast_api_key","$HOME/AppData/Local/vastai/vast_api_key","$HOME/AppData/Roaming/vastai/vast_api_key")
    if ($env:XDG_CONFIG_HOME) { $shdKeyCandidates = @((Join-Path $env:XDG_CONFIG_HOME 'vastai/vast_api_key')) + $shdKeyCandidates }
    $shdKeyPath = $shdKeyCandidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if (!$shdKeyPath) { throw 'Vast CLI credential path missing' }
    $shdVastApiKey = (Get-Content -LiteralPath $shdKeyPath -Raw).Trim()
}
$shdAuth = @{Authorization = 'Bearer ' + $shdVastApiKey}
$shdApi = 'https://console.vast.ai/api/v0'
$shdCurveStop = [DateTimeOffset]'2026-12-04T00:05:07Z'
$shdCurveId = 63966477
while ([DateTimeOffset]::UtcNow -lt $shdCurveStop) { Start-Sleep -Seconds 12 }
for ($shdAttempt=0; $shdAttempt -lt 10; $shdAttempt++) {
    try {
        $shdLive = (Invoke-RestMethod -Method Get -Uri "$shdApi/instances/$shdCurveId/" -Headers $shdAuth -TimeoutSec 12).instances
        if ($shdLive.intended_status -eq 'stopped') { exit 0 }
        if ($shdLive.id -ne $shdCurveId -or $shdLive.label -ne 'snn-shd-learning-curve-20261203') { throw 'Vast scope mismatch' }
        $shdStopped = Invoke-RestMethod -Method Put -Uri "$shdApi/instances/$shdCurveId/" -Headers $shdAuth -ContentType 'application/json' -Body '{"state":"stopped"}' -TimeoutSec 12
        if ($shdStopped.success) { exit 0 }
    } catch { Start-Sleep -Seconds 8 }
}
exit 1
