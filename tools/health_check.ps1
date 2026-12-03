$ErrorActionPreference = "Stop"
$services = @(
  @{ Name = "detector (mock)"; Url = "http://127.0.0.1:8001/health" },
  @{ Name = "mask (mock)"; Url = "http://127.0.0.1:8002/health" },
  @{ Name = "head-cover (mock)"; Url = "http://127.0.0.1:8003/health" },
  @{ Name = "gateway (mock)"; Url = "http://127.0.0.1:8004/health" }
)
$failed = $false
foreach ($service in $services) {
  try {
    $result = Invoke-RestMethod -Method Get -Uri $service.Url -TimeoutSec 4
    Write-Output ("OK  {0}: {1}" -f $service.Name, ($result | ConvertTo-Json -Compress))
  } catch {
    Write-Output ("FAIL {0}: {1}" -f $service.Name, $_.Exception.Message)
    $failed = $true
  }
}
if ($failed) { exit 1 }
