# -*- coding: utf-8 -*-
"""
SAM3模型配置测试脚本
检查模型和配置是否正确
"""

import os
import sys

def check_sam3_model():
    """检查SAM3模型配置"""
    print("=" * 60)
    print("SAM3 Model Configuration Check")
    print("=" * 60)

    # 当前目录
    current_dir = os.getcwd()
    print("\nCurrent directory:", current_dir)

    # 检查模型文件
    model_files = ["sam2_l.pt", "sam2_b.pt", "sam2_t.pt"]
    found_models = []

    for model in model_files:
        model_path = os.path.join(current_dir, model)
        if os.path.exists(model_path):
            size_mb = os.path.getsize(model_path) / 1024 / 1024
            found_models.append((model, size_mb))
            print(f"[OK] Found model: {model} ({size_mb:.1f}MB)")

    if not found_models:
        print("\n[ERROR] No SAM2 model files found!")
        print("\nPlease ensure one of these model files is in current directory:")
        for model in model_files:
            print(f"  - {model}")
        return False

    # 检查app.py配置
    print("\nChecking app.py configuration...")
    try:
        with open('app.py', 'r', encoding='utf-8') as f:
            content = f.read()

        if '"SAM3模型"' in content:
            print("[OK] SAM3 model configured in app.py")

            # 查找配置的模型
            import re
            match = re.search(r'"SAM3模型":\s*"([^"]*)"', content)
            if match:
                configured_model = match.group(1)
                print(f"   Configured model: {configured_model}")

                # 检查配置的模型是否存在
                if os.path.exists(configured_model):
                    print(f"   [OK] Model file exists")
                else:
                    print(f"   [WARNING] Model file not found, need to fix configuration")
                    return False
        else:
            print("[ERROR] SAM3 configuration not found in app.py")
            return False

    except Exception as e:
        print(f"[ERROR] Failed to read app.py: {str(e)}")
        return False

    # 检查index.html
    print("\nChecking index.html...")
    try:
        with open('index.html', 'r', encoding='utf-8') as f:
            content = f.read()

        if 'SAM3' in content and 'text-search-area' in content:
            print("[OK] SAM3 interface added in index.html")
        else:
            print("[ERROR] SAM3 interface not found in index.html")
            return False

    except Exception as e:
        print(f"[ERROR] Failed to read index.html: {str(e)}")
        return False

    print("\n" + "=" * 60)
    print("[SUCCESS] All checks passed!")
    print("\nUsage steps:")
    print("1. Run: python app.py")
    print("2. Open browser: http://127.0.0.1:5000")
    print("3. Find the 'SAM3 Text Search' area with blue border")
    print("4. Enter search text (e.g., flame)")
    print("5. Upload image for detection")
    print("=" * 60)

    return True

if __name__ == "__main__":
    success = check_sam3_model()

    if not success:
        print("\n[WARNING] Configuration check failed, please fix issues mentioned above")
        sys.exit(1)
