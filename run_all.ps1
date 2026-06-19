Write-Host "🧹 Clearing ports 8000-8005..." -ForegroundColor Yellow

# Kill any existing processes holding ports 8000-8005
foreach ($port in @(8000, 8001, 8002, 8003, 8004, 8005)) {
    $pids = (netstat -ano | Select-String ":$port\s" | Select-String "LISTENING" | ForEach-Object {
        ($_ -split '\s+')[-1]
    } | Sort-Object -Unique)

    foreach ($processId in $pids) {
        if ($processId -match '^\d+$' -and $processId -ne '0') {
            try {
                Stop-Process -Id $processId -Force -ErrorAction Stop
                Write-Host "  Killed PID $processId on port $port" -ForegroundColor DarkGray
            } catch {
                Write-Host "  Could not kill PID $processId (already gone)" -ForegroundColor DarkGray
            }
        }
    }
}

Start-Sleep -Seconds 1
Write-Host ""
Write-Host "🚀 Starting Services..." -ForegroundColor Cyan

$ProjectRoot = $PSScriptRoot

Start-Process powershell -ArgumentList "-NoExit", "-Command", "conda activate ai-curriculam; uvicorn standalone_main:app --port 8001" -WorkingDirectory "$ProjectRoot\ai-curriculum-roadmap-generator"

Start-Process powershell -ArgumentList "-NoExit", "-Command", "conda activate new_agent; uvicorn backend:app --port 8002" -WorkingDirectory "$ProjectRoot\AI-Job-Finding-Assistant"

Start-Process powershell -ArgumentList "-NoExit", "-Command", "conda activate quiz; uvicorn app.main:app --port 8003" -WorkingDirectory "$ProjectRoot\AI_powered_Quiz"

Start-Process powershell -ArgumentList "-NoExit", "-Command", "conda activate temp; uvicorn fastapi_room_endpoint:app --port 8004" -WorkingDirectory "$ProjectRoot\Virtual Teacher_correct\Voice-Agent-using-LiveKit-and-Gemini-API\backend"

Start-Process powershell -ArgumentList "-NoExit", "-Command", "conda activate temp; python agent.py dev" -WorkingDirectory "$ProjectRoot\Virtual Teacher_correct\Voice-Agent-using-LiveKit-and-Gemini-API\backend"

Start-Process powershell -ArgumentList "-NoExit", "-Command", "conda activate flowchart_to_code; uvicorn main:app --port 8005" -WorkingDirectory "$ProjectRoot\FlowChart_to_code"

Write-Host ""
Write-Host "✅ All services launched. Gateway: python main.py" -ForegroundColor Green