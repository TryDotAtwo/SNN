$ErrorActionPreference='Stop'
$offer=@(vastai search offers 'num_gpus=1 gpu_name=B200 gpu_ram>=169 dph_total<8 rentable=true reliability>0.95 cuda_max_good>=12.8 direct_port_count>=1' -o dph_total --limit 4 --raw | ConvertFrom-Json)[0]
if ($LASTEXITCODE -ne 0 -or $null -eq $offer) { throw 'No budget-compatible B200 offer' }
$compiledBundle='.vast-next/beam-full-topk-b200-received.tar.gz'
if (-not (Test-Path $compiledBundle)) { throw 'Missing compiled B200 bundle' }
$leaseStart=[DateTimeOffset]::UtcNow
$deadline=$leaseStart.AddMinutes(40)
$receipt=vastai create instance $offer.id --image nvidia/cuda:12.8.1-devel-ubuntu22.04 --disk 22 --label snn-full-top8-100ticks-b200 --ssh --direct --cancel-unavail --raw | ConvertFrom-Json
if ($LASTEXITCODE -ne 0 -or -not $receipt.success -or -not $receipt.new_contract) { throw 'B200 launch failed' }
$instanceId=$receipt.new_contract
"instance=$instanceId offer=$($offer.id) hourly=$($offer.dph_total) started=$leaseStart deadline=$deadline"
"$instanceId" | Set-Content .vast-next/beam-full-topk-b200-instance.txt
$remoteDir='/root/snn-full-top8'
$knownFile='.vast-next/beam-full-topk-b200-known-hosts'
$opts=@('-i',"$env:USERPROFILE/.ssh/id_rsa",'-o','BatchMode=yes','-o','ConnectTimeout=6','-o','ServerAliveInterval=8','-o','ServerAliveCountMax=2','-o',"UserKnownHostsFile=$knownFile",'-o','StrictHostKeyChecking=accept-new')
try {
    $target=$null
    $bootDeadline=$leaseStart.AddMinutes(6)
    while ([DateTimeOffset]::UtcNow -lt $bootDeadline) {
        $uriText=vastai ssh-url $instanceId 2>$null
        if ($LASTEXITCODE -eq 0 -and "$uriText" -match '^ssh://root@[^:]+:[0-9]+$') {
            $uri=[Uri]"$uriText"
            $target="root@$($uri.Host)"
            $sshOpts=$opts+@('-p',"$($uri.Port)",$target)
            $scpOpts=$opts+@('-P',"$($uri.Port)")
            ssh -q @sshOpts 'test -d /usr/local/cuda/lib64 && nvidia-smi --query-gpu=name,memory.free,driver_version --format=csv,noheader'
            if ($LASTEXITCODE -eq 0) { break }
            $target=$null
        }
        Start-Sleep -Seconds 7
    }
    if (-not $target) { throw 'B200 container did not become reachable within six minutes' }
    "guest_ready=$([DateTimeOffset]::UtcNow.ToString('o'))"
    ssh -q @sshOpts 'mkdir -p /root/snn-full-top8'
    if ($LASTEXITCODE -ne 0) { throw 'Could not create B200 run directory' }
    scp -q @scpOpts $compiledBundle .vast-next/beam-full-topk-fixture.tar.gz "${target}:$remoteDir/"
    if ($LASTEXITCODE -ne 0) { throw 'Could not stage the runner and fixture on B200' }
    $seconds=[int]($deadline-[DateTimeOffset]::UtcNow).TotalSeconds-120
    if ($seconds -lt 120) { throw 'Insufficient rental time after staging' }
    $run=@'
set -euo pipefail
cd /root/snn-full-top8
mkdir -p data output
tar -xzf beam-full-topk-b200-received.tar.gz
tar -xzf beam-full-topk-fixture.tar.gz -C data
export LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
ldd ./beam_train ./libshd_cuda.so
if ldd ./beam_train ./libshd_cuda.so | grep -q 'not found'; then exit 1; fi
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version,power.limit --format=csv > output/device.csv
(
    set +e
    timeout -k 20s RUN_SECONDS ./beam_train frontier-train-topk data data/topk_100/topk/trained_topk.f32le output 2 384
    code=$?
    printf '%s\n' "$code" > training.exit
) </dev/null >training.log 2>&1 &
printf 'training_pid=%s\n' "$!"
# end
'@
    $run.Replace('RUN_SECONDS', "$seconds") | ssh -q @sshOpts 'bash -s'
    if ($LASTEXITCODE -ne 0) { throw 'B200 launch script failed' }
    $statusCommand='cd /root/snn-full-top8 && tail -n 8 training.log && if [ -f training.exit ]; then printf "TRAINING_EXIT="; cat training.exit; fi'
    $previous=''
    $exited=$false
    $failedStatus=0
    while ([DateTimeOffset]::UtcNow -lt $deadline.AddSeconds(-70)) {
        $status=(ssh -q @sshOpts $statusCommand) -join "`n"
        if ($LASTEXITCODE -ne 0) {
            $failedStatus++
            if ($failedStatus -gt 3) { throw 'Repeated SSH failures while monitoring B200' }
        } else {
            $failedStatus=0
            if ($status -ne $previous) { "$(Get-Date -Format o) $status"; $previous=$status }
            if ($status -match 'TRAINING_EXIT=(\d+)') {
                $trainingCode=[int]$Matches[1]
                $exited=$true
                break
            }
        }
        Start-Sleep -Seconds 25
    }
    if (-not $exited) { throw 'Rental deadline reached while waiting on the run' }
    $artifact=if ($trainingCode -eq 0) {'top8-full-output.tar.gz'} else {'top8-full-partial.tar.gz'}
    $archiveCommand="cd /root/snn-full-top8 && tar -czf $artifact output training.log training.exit && sha256sum $artifact"
    $expected=(ssh -q @sshOpts $archiveCommand)
    if ($LASTEXITCODE -ne 0 -or "$expected" -notmatch '^([a-f0-9]{64})\s+') { throw 'Could not package B200 result' }
    $expectedHash=$Matches[1]
    $dest='results/beam/topspin8/mlp_teacher/topk_full_100'
    $null=New-Item -ItemType Directory -Force -Path $dest
    scp -q @scpOpts "${target}:$remoteDir/$artifact" "$dest/$artifact"
    if ($LASTEXITCODE -ne 0) { throw 'Could not collect B200 result' }
    if ((Get-FileHash "$dest/$artifact").Hash.ToLowerInvariant() -ne $expectedHash) { throw 'B200 artifact checksum mismatch' }
    tar -xzf "$dest/$artifact" -C $dest
    if ($LASTEXITCODE -ne 0) { throw 'Could not unpack B200 result' }
    "verified_result=$dest/$artifact"
    if ($trainingCode -ne 0) { throw "Training ended with code $trainingCode. Collected the partial result." }
    Get-Content "$dest/output/run.txt","$dest/output/epochs.csv","$dest/output/test_summary.csv","$dest/output/ranking_before.csv","$dest/output/ranking_after.csv"
} finally {
    "stopping_instance=$instanceId"
    vastai stop instance $instanceId
    for ($i=0; $i -lt 12; $i++) {
        $state=vastai show instance $instanceId --raw | ConvertFrom-Json
        if ($LASTEXITCODE -eq 0 -and $state.actual_status -in @('exited','stopped') -and $state.intended_status -in @('exited','stopped')) {
            "stopped_instance=$instanceId"
            break
        }
        Start-Sleep -Seconds 5
    }
}
