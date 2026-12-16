@echo off
title SocialEars by Delta Neurons - Offline App Launcher
cd /d "%~dp0app"
echo ====================================================
echo  SocialEars by Delta Neurons - 100%% Offline ISL App
echo  Opening http://localhost:4173 in your browser...
echo  (Keep this window open while using the app)
echo ====================================================
start "" http://localhost:4173
node node_modules\vite\bin\vite.js preview --host --port 4173
pause
