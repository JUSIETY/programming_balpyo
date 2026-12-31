@echo off
set /p H=Hours to train (example 8): 
cd /d C:\IsaacLab
call isaaclab.bat -p "%~dp0train_g1_skills.py" --hours %H%
pause
