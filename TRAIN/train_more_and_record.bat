@echo off
rem Train every skill further, then record the mission twice (close view and top view).
set H=
set /p H=Hours to train (just press Enter for 8): 
if "%H%"=="" set H=8
cd /d C:\IsaacLab
if errorlevel 1 (
  echo C:\IsaacLab was not found.
  pause
  exit /b 1
)
echo.
echo [1/3] Training for %H% hours. Keep this window open.
call isaaclab.bat -p "%~dp0train_g1_skills.py" --hours %H%
echo.
echo [2/3] Recording the close view
call isaaclab.bat -p "%~dp0run_dk2_plan.py" --map wooddoorsareeasy --record --close
echo.
echo [3/3] Recording the top view
call isaaclab.bat -p "%~dp0run_dk2_plan.py" --map wooddoorsareeasy --record
echo.
echo Training log: %~dp0models\skills_train\log.txt
echo Videos: %~dp0videos
if exist "%~dp0videos" start "" "%~dp0videos"
pause
