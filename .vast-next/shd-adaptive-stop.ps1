param(
    [switch] $Now,
    [Parameter(Mandatory)] [int] $Id,
    [Parameter(Mandatory)] [string] $Label
)
$ErrorActionPreference = 'Stop'
$deadline = [DateTimeOffset]'2026-12-04T17:30:00Z'
while (!$Now -and [DateTimeOffset]::UtcNow -lt $deadline) { Start-Sleep -Seconds 20 }
for ($attempt = 0; $attempt -lt 12; $attempt++) {
    $live = vastai show instances --raw | Out-String | ConvertFrom-Json | Where-Object id -eq $id
    if (!$live -or $live.intended_status -eq 'stopped') { exit 0 }
    if ($live.label -ne $label) { throw 'Vast instance label mismatch' }
    vastai stop instance $id --retry 1
    if ($LASTEXITCODE -eq 0) { exit 0 }
    Start-Sleep -Seconds 10
}
throw 'Vast stop did not confirm success'
