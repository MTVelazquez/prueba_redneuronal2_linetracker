@echo off
setlocal EnableExtensions EnableDelayedExpansion

:: ========= CONFIG =========
set "PORT=23005"
set "SCENE_NAME=linefollower.ttt"
set "WAIT_ZMQ=6"
set "MODEL=best_genome_final.json"
:: ==========================

set "ROOT=%~dp0"
set "PY="
set "COPPELIA="
set "SCENE="

:: Python
if exist "C:\Python313\python.exe" set "PY=C:\Python313\python.exe"
if not defined PY for /f "delims=" %%P in ('where python 2^>nul') do set "PY=%%~fP"
if not defined PY for /f "delims=" %%P in ('where py 2^>nul') do set "PY=%%~fP -3"
if not defined PY (
  echo [ERROR] No hay Python en PATH.
  pause & exit /b 1
)

:: Coppelia
for %%P in (
  "C:\Program Files\CoppeliaRobotics\CoppeliaSimEdu\coppeliaSim.exe"
  "C:\Program Files\CoppeliaSimEdu\coppeliaSim.exe"
) do if exist %%~fP set "COPPELIA=%%~fP"
if not defined COPPELIA for /f "delims=" %%I in ('where coppeliaSim.exe 2^>nul') do set "COPPELIA=%%~fI"
if not defined COPPELIA (
  echo [ERROR] No se encontro coppeliaSim.exe. Ajusta ruta.
  pause & exit /b 1
)

:: Escena
for %%S in (
  "%ROOT%%SCENE_NAME%"
  "%ROOT%..\%SCENE_NAME%"
  "%ROOT%..\CoppeliaSim2\%SCENE_NAME%"
) do if exist %%~fS set "SCENE=%%~fS"

if not exist "%ROOT%.venv" (
  "%PY%" -m venv "%ROOT%.venv"
)
call "%ROOT%.venv\Scripts\activate.bat"
python -m pip install -U pip >nul
python -m pip install -q numpy pyyaml coppeliasim-zmqremoteapi-client >nul

echo ============================================================
echo [1/3] Abriendo CoppeliaSim para EVAL...
echo ============================================================
if defined SCENE (
  start "CoppeliaSim-%PORT%" "%COPPELIA%" -GzmqRemoteApi.rpcPort=%PORT% "%SCENE%"
) else (
  start "CoppeliaSim-%PORT%" "%COPPELIA%" -GzmqRemoteApi.rpcPort=%PORT%"
)
timeout /t %WAIT_ZMQ% >nul

:: Preflight + start
set "BOOT=%ROOT%__pre_eval.py"
> "%BOOT%" echo import sys,time,numpy as np
>>"%BOOT%" echo from coppeliasim_zmqremoteapi_client import RemoteAPIClient
>>"%BOOT%" echo p=int(sys.argv[1]); c=RemoteAPIClient('localhost',p); s=c.getObject('sim'); s.setStepping(True)
>>"%BOOT%" echo try: s.startSimulation()
>>"%BOOT%" echo except: pass
>>"%BOOT%" echo time.sleep(0.5)
>>"%BOOT%" echo print('[EVAL] sim ready on',p)
python "%BOOT%" %PORT%

echo.
echo ============================================================
echo [2/3] Ejecutando SOLO EVALUACION con el mejor modelo...
echo ============================================================
python -u "%ROOT%train_nn2.py" --cfg "%ROOT%config\config.yaml" --ports %PORT% --just_eval 1 --model "%ROOT%%MODEL%" --kill_on_negative 1 --spin_guard 1

echo.
echo ============================================================
echo [3/3] Cerrar cuando termines de mirar la simulacion.
echo ============================================================
pause
endlocal
