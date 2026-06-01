"""
SAM模型自动下载脚本
支持多种SAM模型下载：
1. SAM 2 (Meta官方最新版本)
2. Ultralytics SAM
3. 直接下载链接
4. 支持代理设置
"""

import os
import sys
import urllib.request
from pathlib import Path

# ======== 代理配置 ========
PROXY_HOST = "127.0.0.1"
PROXY_PORT = "7897"
PROXY_URL = f"http://{PROXY_HOST}:{PROXY_PORT}"

def setup_proxy():
    """配置代理"""
    return {
        'http': PROXY_URL,
        'https': PROXY_URL
    }

def download_with_progress(url, dest_path, desc="下载中", use_proxy=True):
    """带进度条的下载函数（支持代理）"""
    def report_progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        percent = min(100, (downloaded / total_size * 100) if total_size > 0 else 0)
        mb_downloaded = downloaded / 1024 / 1024
        mb_total = total_size / 1024 / 1024
        print(f"\r{desc}: {percent:.1f}% ({mb_downloaded:.1f}MB / {mb_total:.1f}MB)", end='')

    try:
        print(f"\n开始下载: {url}")
        if use_proxy:
            print(f"使用代理: {PROXY_URL}")

        # 创建请求对象
        req = urllib.request.Request(url)
        req.add_header('User-Agent', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36')

        # 设置代理
        if use_proxy:
            proxy_handler = urllib.request.ProxyHandler({
                'http': PROXY_URL,
                'https': PROXY_URL
            })
            opener = urllib.request.build_opener(proxy_handler)
            urllib.request.install_opener(opener)

        # 下载文件
        urllib.request.urlretrieve(url, dest_path, reporthook=report_progress)
        print()  # 换行
        return True
    except Exception as e:
        print(f"\n下载失败: {str(e)}")
        return False

def download_sam2_model():
    """下载SAM 2模型 (推荐)"""
    print("=" * 60)
    print("正在下载 SAM 2 模型...")
    print("模型大小: 约 70-150MB")
    print("=" * 60)

    # SAM 2 模型有多种尺寸：
    models = {
        "1": {
            "name": "sam2_hiera_large.pth",
            "desc": "sam2_hiera_large (最准确，约150MB)",
            "url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/sam2_hiera_large.pth",
            "hf_url": "https://huggingface.co/facebook/sam2-hiera/resolve/main/sam2_hiera_large.pth"
        },
        "2": {
            "name": "sam2_hiera_base.pth",
            "desc": "sam2_hiera_base (平衡，约75MB)",
            "url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/sam2_hiera_base.pth",
            "hf_url": "https://huggingface.co/facebook/sam2-hiera/resolve/main/sam2_hiera_base.pth"
        },
        "3": {
            "name": "sam2_hiera_small.pth",
            "desc": "sam2_hiera_small (最快，约40MB)",
            "url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/sam2_hiera_small.pth",
            "hf_url": "https://huggingface.co/facebook/sam2-hiera/resolve/main/sam2_hiera_small.pth"
        }
    }

    print("\n请选择要下载的SAM 2模型:")
    print("1. sam2_hiera_large (最准确，约150MB)")
    print("2. sam2_hiera_base (平衡，约75MB)")
    print("3. sam2_hiera_small (最快，约40MB)")

    choice = input("\n请输入选项 (1-3，默认2): ").strip() or "2"

    if choice not in models:
        print("无效选项，使用默认模型: sam2_hiera_base")
        choice = "2"

    model_info = models[choice]
    model_filename = model_info["name"]

    # 优先使用Hugging Face镜像（更稳定）
    print(f"\n📥 准备下载 {model_info['desc']}...")

    # 方式1: 使用huggingface_hub（带代理）
    try:
        from huggingface_hub import hf_hub_download
        print("尝试使用 Hugging Face 下载...")

        # 设置代理环境变量
        os.environ['HTTP_PROXY'] = PROXY_URL
        os.environ['HTTPS_PROXY'] = PROXY_URL

        model_path = hf_hub_download(
            repo_id="facebook/sam2-hiera",
            filename=model_filename,
            local_dir=".",
            local_dir_use_symlinks=False
        )
        print(f"\n✅ 模型下载完成: {model_path}")
        print(f"文件大小: {os.path.getsize(model_path) / 1024 / 1024:.1f} MB")
        return model_path
    except ImportError:
        print("未安装 huggingface_hub，尝试直接下载...")
    except Exception as e:
        print(f"Hugging Face 下载失败: {str(e)}")
        print("尝试直接下载...")

    # 方式2: 直接下载（带代理）
    dest_path = os.path.abspath(model_filename)

    # 先尝试Hugging Face直接链接（更稳定）
    print(f"\n从 Hugging Face 镜像下载...")
    if download_with_progress(model_info["hf_url"], dest_path, "下载进度", use_proxy=True):
        print(f"\n✅ 模型下载完成: {dest_path}")
        print(f"文件大小: {os.path.getsize(dest_path) / 1024 / 1024:.1f} MB")
        return dest_path

    # 如果失败，尝试GitHub
    print(f"\n从 GitHub 下载...")
    if download_with_progress(model_info["url"], dest_path, "下载进度", use_proxy=True):
        print(f"\n✅ 模型下载完成: {dest_path}")
        print(f"文件大小: {os.path.getsize(dest_path) / 1024 / 1024:.1f} MB")
        return dest_path

    print(f"\n❌ 所有下载方式均失败")
    print(f"\n💡 手动下载链接（请复制到浏览器下载）:")
    print(f"1. Hugging Face: {model_info['hf_url']}")
    print(f"2. GitHub: {model_info['url']}")
    print(f"\n下载后请放到当前目录: {os.getcwd()}")

    return None

def download_ultralytics_sam():
    """使用ultralytics下载SAM模型（避免GitHub限流，带代理）"""
    print("\n" + "=" * 60)
    print("使用 Ultralytics 直接下载 SAM 模型...")
    print(f"代理设置: {PROXY_URL}")
    print("=" * 60)

    # Ultralytics SAM模型直接下载链接
    models = {
        "1": {
            "name": "sam2_t.pt",
            "desc": "sam2_t.pt (最小最快，约40MB)",
            "url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/sam2_t.pt"
        },
        "2": {
            "name": "sam2_s.pt",
            "desc": "sam2_s.pt (小型，约60MB)",
            "url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/sam2_s.pt"
        },
        "3": {
            "name": "sam2_b.pt",
            "desc": "sam2_b.pt (中型，推荐，约75MB)",
            "url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/sam2_b.pt"
        },
        "4": {
            "name": "sam2_l.pt",
            "desc": "sam2_l.pt (大型最准确，约150MB)",
            "url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/sam2_l.pt"
        },
    }

    print("\n请选择要下载的SAM模型:")
    print("1. sam2_t.pt (最小最快，约40MB)")
    print("2. sam2_s.pt (小型，约60MB)")
    print("3. sam2_b.pt (中型，推荐，约75MB)")
    print("4. sam2_l.pt (大型最准确，约150MB)")

    choice = input("\n请输入选项 (1-4，默认3): ").strip() or "3"

    if choice not in models:
        print("无效选项，使用默认模型: sam2_b.pt")
        choice = "3"

    model_info = models[choice]
    model_name = model_info["name"]
    dest_path = os.path.abspath(model_name)

    print(f"\n正在下载 {model_info['desc']}...")

    # 直接下载模型文件（带代理）
    if download_with_progress(model_info["url"], dest_path, "下载进度", use_proxy=True):
        print(f"\n✅ 模型下载完成: {dest_path}")
        print(f"文件大小: {os.path.getsize(dest_path) / 1024 / 1024:.1f} MB")
        return dest_path
    else:
        print(f"\n❌ 下载失败")
        print(f"\n💡 手动下载链接（请复制到浏览器下载）:")
        print(f"{model_info['url']}")
        print(f"\n下载后请放到当前目录: {os.getcwd()}")
        return None

def update_app_config(model_path):
    """自动更新app.py中的模型配置"""
    if not model_path or not os.path.exists(model_path):
        return False

    app_file = "app.py"
    if not os.path.exists(app_file):
        return False

    try:
        with open(app_file, 'r', encoding='utf-8') as f:
            content = f.read()

        # 查找并替换SAM3_MODELS配置
        import re
        pattern = r'"SAM3模型":\s*"[^"]*"'
        replacement = f'"SAM3模型": r"{model_path}"'

        new_content = re.sub(pattern, replacement, content)

        if new_content != content:
            with open(app_file, 'w', encoding='utf-8') as f:
                f.write(new_content)
            print(f"\n✅ 已自动更新 app.py 中的模型路径配置")
            return True
    except Exception as e:
        print(f"\n⚠️ 自动更新配置失败: {str(e)}")

    return False

def main():
    """主函数"""
    print("\n🚀 SAM 模型下载工具")
    print("=" * 60)
    print("当前目录:", os.getcwd())
    print(f"代理设置: {PROXY_URL}")

    # 选择下载方式
    print("\n请选择下载方式:")
    print("1. 从 Hugging Face 下载 SAM 2 (推荐，更稳定)")
    print("2. 从 GitHub 直接下载 SAM 模型")

    method = input("\n请选择 (1-2，默认1): ").strip() or "1"

    model_path = None
    if method == "1":
        model_path = download_sam2_model()
    else:
        model_path = download_ultralytics_sam()

    if model_path and os.path.exists(model_path):
        print("\n" + "=" * 60)
        print("🎉 下载完成!")
        print(f"模型路径: {model_path}")
        print(f"文件大小: {os.path.getsize(model_path) / 1024 / 1024:.1f} MB")

        # 自动更新配置
        if update_app_config(model_path):
            print("✅ 配置已自动更新，可以直接使用！")
        else:
            print("\n💡 请手动将以下路径复制到 app.py 中的 SAM3_MODELS 配置:")
            print(f'   "SAM3模型": r"{model_path}"')

        print("=" * 60)
    else:
        print("\n❌ 下载失败")
        print("\n💡 其他解决方案:")
        print("1. 检查网络连接")
        print("2. 检查代理是否开启: " + PROXY_URL)
        print("3. 手动下载后放到项目目录")
        print("\n📚 更多帮助请查看: SAM3使用说明.md")

if __name__ == "__main__":
    main()
