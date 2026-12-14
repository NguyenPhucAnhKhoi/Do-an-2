@echo off
setlocal
chcp 65001 >nul
color 0A
cd /d "%~dp0"

REM === Cau hinh trong so (~65% tong suc nang cho Pose, ~30% cho Synthetic) ===
set "POSE_WEIGHT=1.5"
set "SYNTH_WEIGHT=1.1"
set "KINEMATIC_WEIGHT=0.75"
set "UNKNOWN_WEIGHT=1.05"
set "POSE_RATIO=0.55"

echo ============================================================
echo   VSL RETRAIN PIPELINE (Pose + Synthetic + Hard-Neg UNKNOWN)
echo   Pose weight      : %POSE_WEIGHT%
echo   Synthetic weight : %SYNTH_WEIGHT%
echo   Kinematic weight : %KINEMATIC_WEIGHT%
echo   Unknown weight   : %UNKNOWN_WEIGHT%
echo   Pose quota ratio : %POSE_RATIO%
echo ============================================================
echo.

echo [1/2] Dang tao dataset tu assets\pose_sample va assets\synthetic...
python -u ml\0_build_synthetic_dataset.py --pose-weight %POSE_WEIGHT% --synth-weight %SYNTH_WEIGHT% --kinematic-weight %KINEMATIC_WEIGHT% --unknown-weight %UNKNOWN_WEIGHT% --pose-ratio %POSE_RATIO%
if errorlevel 1 (
    echo.
    echo [LOI] Tao dataset that bai!
    if /I not "%~1"=="--no-pause" pause
    exit /b 1
)

echo.
echo [2/2] Dang train HandPoseMLP va xuat ONNX + OOD prototypes...
python -u ml\2_train_export.py
if errorlevel 1 (
    echo.
    echo [LOI] Train model that bai!
    if /I not "%~1"=="--no-pause" pause
    exit /b 1
)

echo.
echo ============================================================
echo   HOAN TAT RETRAIN!
echo   - data\hand_dataset.npz
echo   - models\sign_classifier.onnx
echo   - models\ood_prototypes.npz / models\ood_prototypes.json
echo   - models\labels.json
echo ============================================================
if /I not "%~1"=="--no-pause" pause
endlocal
