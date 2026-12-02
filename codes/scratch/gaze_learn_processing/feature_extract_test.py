import pandas as pd
import numpy as np


# --- 1. 模拟一个微型的 df_all ---
def create_mock_df_all():
    # 模拟 60Hz 数据，时间戳从 1000000 (1s) 开始
    data = []
    # 场景：Participant P1, Story Stad, Condition Complex
    # 我们模拟 Word "Smusi" 的三次出现：48s, 81s, 370s (对应 GESTURE_TIMESTAMPS)

    # 构造第一个手势窗口的数据 (48s附近)
    # 47s - 51s (带buffer)
    for t in range(47000000, 51000000, 16666):
        data.append(["test_file.pq", "P1", "Stad", "Complex", 1, t, "Fixation", 100, 200, 100, 100])

    # 构造一些不在窗口内的数据 (干扰项)
    data.append(["test_file.pq", "P1", "Stad", "Complex", 1, 60000000, "Saccade", 0, 0, 0, 0])

    cols = ["File_name", "Participant", "Story", "Condition", "Session_order",
            "Recording timestamp", "Eye movement type", "Eye movement type index",
            "Gaze event duration", "Fixation point X", "Fixation point Y"]
    df = pd.DataFrame(data, columns=cols)

    # 模拟得分列
    df["verbale score 1"] = 10
    df["verbale score 2"] = 5
    df["verbale score 3"] = 8

    # 关键：模拟注入的 Video_Start_TS (假设视频从 0 开始)
    df["Video_Start_TS"] = 0

    return df


# --- 2. 简化版的任务2测试逻辑 ---
def test_task2_logic():
    df_all = create_mock_df_all()

    # 这里的配置直接用你代码里的
    GESTURE_TIMESTAMPS = {'stad': {'complex': {'Smusi': [(48.0, 50.0), (81.0, 83.0), (370.0, 373.0)]}}}
    WORD_TO_SCORE_COL = {'Smusi': 'verbale score 1'}
    BUFFER_S = 1.0

    gesture_window_results = []

    # 模拟 main 函数里的循环
    fname = "test_file.pq"
    df_file = df_all[df_all['File_name'] == fname]
    story_key = "stad"
    condition_key = "complex"
    v_start_ts = df_file['Video_Start_TS'].iloc[0]

    # --- 开始测试任务2的核心代码段 ---
    if v_start_ts is not None and story_key in GESTURE_TIMESTAMPS:
        if condition_key in GESTURE_TIMESTAMPS[story_key]:
            current_timestamps = GESTURE_TIMESTAMPS[story_key][condition_key]

            for word, time_pairs in current_timestamps.items():
                window_results = []
                row_gest = {"File_name": fname, "Word": word}

                # 1. 循环提取每一次出现的明细列
                for idx, (rel_start, rel_end) in enumerate(time_pairs):
                    occ_num = idx + 1
                    # 这里检查单位转换是否正确 (* 1000000)
                    t1 = v_start_ts + (rel_start - BUFFER_S) * 1000000
                    t2 = v_start_ts + (rel_end + BUFFER_S) * 1000000

                    df_window = df_file[(df_file['Recording timestamp'] >= t1) &
                                        (df_file['Recording timestamp'] <= t2)]

                    # 模拟 features_extract
                    win_feat = {"num_fix": len(df_window) // 10, "mean_fix_dur": 200.0}
                    window_results.append(win_feat)

                    row_gest[f"occ{occ_num}_num_fix"] = win_feat["num_fix"]

                # 2. 汇总
                df_temp = pd.DataFrame(window_results)
                row_gest["num_fix_total"] = df_temp["num_fix"].sum()
                gesture_window_results.append(row_gest)

    # 打印结果
    result_df = pd.DataFrame(gesture_window_results)
    print("--- 任务2 逻辑测试输出 ---")
    print(result_df)

    if result_df.iloc[0]['occ1_num_fix'] > 0:
        print("\n✅ 测试通过：成功切片并提取了数据！单位转换 (1000000) 正确。")
    else:
        print("\n❌ 测试失败：未能切到数据，请检查时间戳匹配逻辑。")


if __name__ == "__main__":
    test_task2_logic()