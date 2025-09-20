import cv2
import numpy as np
import requests
import os
import time
import json
import concurrent.futures
from functools import partial
import gc
import hashlib

# --- 配置区 ---
# 首次运行时，将使用此范围初始化进度文件
TOTAL_QQ_START = 1
TOTAL_QQ_END = 4300000000

# 匹配阈值
GOOD_MATCH_THRESHOLD = 40
SIMILARITY_THRESHOLD = 0.7

# 性能设置
BATCH_SIZE = 1000         # 进度保存的粒度（每处理n个就保存一次）
MAX_WORKERS = 20           # 并发线程数

# --- 内部配置 ---
SOURCE_IMAGE_NAME = "source.png"
PROGRESS_FILE = "scan_progress.json"
HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
}
DEFAULT_AVATAR_SIGNATURES = {
    (971, 'f4da77884bee3c5ce0306fc787c3fe4600ef6fe96a4aa5eba0c711d414c2dda7'),
    (1512, 'd3b86c828178ce7a598e86eb74c8dc1b1c3948f9cbd01aece8eeb3915a7dcc06'),
}
# --- 配置区结束 ---

def find_best_match(source_img_color, source_kps, source_des, template_img_gray, template_img_color, orb, bf):
    if template_img_gray is None or template_img_color is None: return 0, 0.0
    template_kps, template_des = orb.detectAndCompute(template_img_gray, None)
    num_good_matches = 0
    if template_des is not None and len(template_des) >= 2:
        try:
            matches = bf.knnMatch(source_des, template_des, k=2)
            good_matches = []
            for m, n in matches:
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)
            num_good_matches = len(good_matches)
        except (cv2.error, ValueError): pass
    similarity_score = 0.0
    if not (template_img_color.shape[0] > source_img_color.shape[0] or template_img_color.shape[1] > source_img_color.shape[1]):
        res = cv2.matchTemplate(source_img_color, template_img_color, cv2.TM_CCOEFF_NORMED)
        _min_val, max_val, _min_loc, _max_loc = cv2.minMaxLoc(res)
        similarity_score = float(max_val)
    return num_good_matches, similarity_score

def process_qq_number(qq_number, source_image_color, source_keypoints, source_descriptors, orb, bf):
    response = None; avatar_data = None; avatar_image_color = None; avatar_image_gray = None
    try:
        avatar_url = f"https://q1.qlogo.cn/g?b=qq&nk={qq_number}&s=640"
        response = requests.get(avatar_url, headers=HEADERS, timeout=15)
        if response.status_code != 200: return (qq_number, "request_failed")
        content = response.content
        current_size = len(content)
        current_hash = hashlib.sha256(content).hexdigest()
        if (current_size, current_hash) in DEFAULT_AVATAR_SIGNATURES:
            return (qq_number, "skipped_default")
        if len(content) < 100: return (qq_number, "invalid_content")
        avatar_data = np.frombuffer(content, np.uint8)
        avatar_image_color = cv2.imdecode(avatar_data, cv2.IMREAD_COLOR)
        if avatar_image_color is None: return (qq_number, "decode_failed")
        avatar_image_gray = cv2.cvtColor(avatar_image_color, cv2.COLOR_BGR2GRAY)
        num_matches, similarity = find_best_match(source_image_color, source_keypoints, source_descriptors, avatar_image_gray, avatar_image_color, orb, bf)
        if num_matches >= GOOD_MATCH_THRESHOLD and similarity >= SIMILARITY_THRESHOLD:
            return (qq_number, "matched", num_matches, similarity, avatar_url)
        else:
            return (qq_number, "not_matched", num_matches, similarity)
    except requests.exceptions.RequestException: return (qq_number, "request_exception")
    except Exception: return (qq_number, "unknown_error")
    finally:
        del response; del avatar_data; del avatar_image_color; del avatar_image_gray; gc.collect()

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    progress_path = os.path.join(script_dir, PROGRESS_FILE)

    if os.path.exists(progress_path):
        with open(progress_path, 'r') as f: progress_data = json.load(f)
    else:
        progress_data = {"total_range_start": TOTAL_QQ_START, "total_range_end": TOTAL_QQ_END, "last_scanned_qq": TOTAL_QQ_START - 1}
        with open(progress_path, 'w') as f: json.dump(progress_data, f, indent=4)
    
    if progress_data["last_scanned_qq"] >= progress_data["total_range_end"]: print("恭喜！所有QQ号都已扫描完毕！"); return

    orb = cv2.ORB_create(nfeatures=2000); bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    source_image_path = os.path.join(script_dir, SOURCE_IMAGE_NAME)
    if not os.path.exists(source_image_path): print(f"[错误] 源图片 '{SOURCE_IMAGE_NAME}' 未找到。"); return
    source_image_color = cv2.imread(source_image_path)
    if source_image_color is None: print(f"[错误] 无法读取图片 '{SOURCE_IMAGE_NAME}' 。" ); return
    source_image_gray = cv2.cvtColor(source_image_color, cv2.COLOR_BGR2GRAY)
    source_keypoints, source_descriptors = orb.detectAndCompute(source_image_gray, None)
    if source_descriptors is None: print("[错误] 无法从源图片中提取特征点。" ); return
    print(f"源图片特征分析完成。")

    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S"); log_filename = f"matches_{timestamp}.txt"; match_log_path = os.path.join(script_dir, log_filename)
    total_found_matches = []
    
    main_batch_start = progress_data["last_scanned_qq"] + 1
    main_batch_end = progress_data["total_range_end"]

    print(f"--- 开始扫描任务: {main_batch_start} - {main_batch_end} ---" )
    
    for batch_start in range(main_batch_start, main_batch_end + 1, BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE - 1, main_batch_end)
        qq_numbers_to_scan = range(batch_start, batch_end + 1)
        print(f"\n-- 处理批次: {batch_start} - {batch_end} --")
        task_function = partial(process_qq_number, source_image_color=source_image_color, source_keypoints=source_keypoints, source_descriptors=source_descriptors, orb=orb, bf=bf)
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {executor.submit(task_function, qq): qq for qq in qq_numbers_to_scan}
            for future in concurrent.futures.as_completed(futures):
                res = future.result()
                if not res: continue
                qq, status, *data = res
                if status == "skipped_default":
                    print(f"[{qq}] 跳过默认头像。")
                elif status == "not_matched":
                    print(f"[{qq}] 未匹配。匹配点: {data[0]}, 相似度: {data[1]:.4f}")
                elif status == "matched":
                    total_found_matches.append(res)
                    matches, similarity, avatar_url = data
                    match_info_display = (f"\n...发现匹配: QQ={qq}, 点={matches}, 相似度={similarity:.4f}...")
                    print(match_info_display)
                    with open(match_log_path, 'a', encoding='utf-8') as f:
                        f.write(f"QQ: {qq}, Matches: {matches}, Similarity: {similarity:.4f}, URL: {avatar_url}\n")
        progress_data["last_scanned_qq"] = batch_end
        with open(progress_path, 'w') as f:
            json.dump(progress_data, f, indent=4)
        print(f"-- 批次完成。进度已保存，最后扫描的QQ号为: {batch_end} --")

    print("-" * 30)
    print(f"所有批次扫描完成。共找到 {len(total_found_matches)} 个匹配项。")

if __name__ == "__main__":
    main()