@echo on
setlocal EnableExtensions EnableDelayedExpansion
chcp 65001 >nul

REM ============================================================
REM  RUN_TRAIN (DEBUG) - 4 instancias GUI con ZMQ + entrenamiento
REM  - NO cierra la ventana (siempre hace PAUSE)
REM  - Autodetecta coppeliaSim.exe; si no, edita la variable COPPELIA abajo
REM ============================================================

REM ----- Rutas base -----
set "ROOT=%~dp0"
for %%# in ("%ROOT:~0,-1%") do set "ROOT=%%~f#\"
set "SCENE=%ROOT%..\linefollower.ttt"

REM ----- Puertos (4 instancias) -----
set "PORTS=23000 23001 23002 23003"
set "BOOT_WAIT=12"

REM ----- Intentar autodetectar CoppeliaSim -----
set "COPPELIA="
for %%p in ("%ProgramFiles%\CoppeliaSimEdu\coppeliaSim.exe" ^
            "%ProgramFiles%\CoppeliaSim\coppeliaSim.exe" ^
            "%ProgramFiles(x86)%\CoppeliaSimEdu\coppeliaSim.exe" ^
            "%ProgramFiles(x86)%\CoppeliaSim\coppeliaSim.exe") do (
    if exist "%%~p" set "COPPELIA=%%~p"
)
if not defined COPPELIA (
  for /f "delims=" %%f in ('where /r "%ProgramFiles%" coppeliaSim.exe 2^>nul') do (
    if not defined COPPELIA set "COPPELIA=%%f"
  )
)

REM --- Si no encontró, PON AQUÍ TU RUTA MANUAL ---
if not defined COPPELIA set "COPPELIA=C:\Program Files\CoppeliaSimEdu\coppeliaSim.exe"

echo.
echo =============================================
echo Carpeta trabajo : "%ROOT%"
echo Escena          : "%SCENE%"
echo CoppeliaSim     : "%COPPELIA%"
echo Puertos         : %PORTS%
echo =============================================
echo.

if not exist "%COPPELIA%" (
  echo [ERROR] No se encontro coppeliaSim.exe. Edita la variable COPPELIA.
  goto :END
)
if not exist "%SCENE%" (
  echo [ERROR] No se encontro la escena: "%SCENE%"
  goto :END
)

REM ----- Resolver Python -----
set "PY=py -3"
%PY% -c "print('ok')" >nul 2>&1 || set "PY=python"
%PY% -c "print('ok')" >nul 2>&1 || (
  echo [ERROR] Python no esta en PATH.
  goto :END
)

echo [1/4] Lanzando CoppeliaSim con ZMQ (verbose)...
for %%P in (%PORTS%) do (
  echo    - Puerto %%P
  start "CoppeliaSim %%P" "%COPPELIA%" -GzmqRemoteApi.rpcPort=%%P -GzmqRemoteApi.verbose=1 "%SCENE%"
  timeout /t 1 >nul
)

echo [2/4] Esperando %BOOT_WAIT%s a que levante ZMQ...
timeout /t %BOOT_WAIT% >nul

REM ----- Entorno Python local -----
if not exist "%ROOT%.venv" (
  %PY% -m venv "%ROOT%.venv" || goto :END
)
call "%ROOT%.venv\Scripts\activate.bat"
python -m pip install -U pip >nul
python -m pip install -q numpy pyyaml coppeliasim-zmqremoteapi-client >nul

REM ----- Elegir script de entrenamiento -----
set "TRAIN=%ROOT%train_nn2.py"
if not exist "%TRAIN%" set "TRAIN=%ROOT%neuroevo_linefollower_mejorado.py"
if not exist "%TRAIN%" (
  echo [ERROR] No se encontro train_nn2.py ni neuroevo_linefollower_mejorado.py
  goto :END
)

echo [3/4] Entrenando (log: "%ROOT%training.log")...
python -u "%TRAIN%" --ports %PORTS% --kill_on_negative 1 --spin_guard 1 > "%ROOT%training.log" 2>&1
set "ERR=%ERRORLEVEL%"
echo Codigo de salida: %ERR%
if not "%ERR%"=="0" (
  echo [ERROR] Revisa "%ROOT%training.log"
)

echo [4/4] Listo. Cierra CoppeliaSim manualmente si lo deseas.

:END
echo.
echo ===== FIN (la ventana se mantiene abierta) =====
pause
endlocal
