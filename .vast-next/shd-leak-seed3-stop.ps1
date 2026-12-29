$ErrorActionPreference = 'Stop'
$deadline = [DateTimeOffset]'2026-12-04T13:20:00Z'
$id = 64055786
$label = 'snn-shd-leak-seed3-20261204'
while ([DateTimeOffset]::UtcNow -lt $deadline) { Start-Sleep -Seconds 20 }
for ($attempt = 0; $attempt -lt 12; $attempt++) {
    $live = vastai show instances --raw | Out-String | ConvertFrom-Json | Where-Object id -eq $id
    if (!$live -or $live.intended_status -eq 'stopped') { exit 0 }
    if ($live.label -ne $label) { throw 'Vast instance label mismatch' }
    $answer = vastai stop instance $id --retry 1 --raw | Out-String | ConvertFrom-Json
    if ($answer.success) { exit 0 }
    Start-Sleep -Seconds 10
}
throw 'Vast stop did not confirm success'
