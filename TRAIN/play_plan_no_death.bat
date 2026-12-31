@echo off
rem The robot can be hit but does not die. Same as play_plan.bat otherwise.
cd /d C:\IsaacLab
call isaaclab.bat -p "%~dp0run_dk2_plan.py" --map wooddoorsareeasy --record --no_damage
echo.
echo Video folder: %~dp0videos
if exist "%~dp0videos" start "" "%~dp0videos"
pause
