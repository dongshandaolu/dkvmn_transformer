import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from tqdm import tqdm
from sklearn.model_selection import GroupKFold
from irt_params import TwoPL
import os


class DATA_RAW:
    def __init__(self, n_question, seqlen, separate_char, name="data_raw"):
        self.n_question = n_question
        self.seqlen = seqlen
        self.separate_char = separate_char
        self.name = name

    def max_len_adjust(self, students, num_steps):
        adjusted_students = []
        for seq in students:
            if len(seq) > num_steps:
                adjusted_students.append(seq[:num_steps])
            else:
                adjusted_students.append(seq)
        return adjusted_students


class DATA_ENHANCED(DATA_RAW):
    def __init__(self, n_question, seqlen, separate_char, irt_params_path=None, name="data_enhanced",
                 data_cache_dir="./processed_data"):
        super().__init__(n_question, seqlen, separate_char, name)
        self.irt_params = self._load_irt_params(irt_params_path) if irt_params_path else None
        self.data_cache_dir = data_cache_dir
        os.makedirs(self.data_cache_dir, exist_ok=True)

    def get_cache_file_path(self, file_name, fold_idx=None):
        base_name = Path(file_name).stem
        if fold_idx is not None:
            return os.path.join(self.data_cache_dir, f"{base_name}_fold_{fold_idx}.pkl")
        else:
            return os.path.join(self.data_cache_dir, f"{base_name}_all_data.pkl")

    def _load_irt_params(self, irt_path):
        if irt_path and Path.exists(Path(irt_path)):
            irt_df = pd.read_csv(irt_path)
            return {
                row['problem_id']: (row['difficulty'], row['discrimination'])
                for _, row in irt_df.iterrows()
            }
        else:
            print("Warning: IRT parameters file not found, using default values")
            return {}

    def load_all_students_data(self, file_name):
        print('Loading all students data...')
        features = ['skill_id', 'correct', 'user_id', 'ms_first_response', 'problem_id']

        try:
            all_data = pd.read_csv(file_name, encoding='ISO-8859-1', low_memory=False)
            filtered_data = all_data[features]
            filtered_data = filtered_data[filtered_data['ms_first_response'] > 0]
            filtered_data = filtered_data.dropna(subset=['skill_id', 'problem_id'])

            # 按学生组织数据
            students_data = {}
            for _, row in tqdm(filtered_data.iterrows(), total=len(filtered_data)):
                user_id = int(row['user_id'])
                skill_id = int(row['skill_id'])
                correct = int(row['correct'])
                timestamp = row['ms_first_response']
                problem_id = int(row['problem_id'])

                record = (skill_id, correct, timestamp, problem_id)
                if user_id in students_data:
                    students_data[user_id].append(record)
                else:
                    students_data[user_id] = [record]

            # 按时间排序并计算时间间隔
            for user_id in students_data:
                records = students_data[user_id]
                records.sort(key=lambda x: x[2])  # 按时间戳排序

                # 计算时间间隔
                timestamp_list = [r[2] for r in records]
                intervals = [0.0]  # 第一条记录间隔为0
                for i in range(1, len(timestamp_list)):
                    intervals.append(timestamp_list[i] - timestamp_list[i - 1])

                students_data[user_id] = [
                    (records[i][0], records[i][1], intervals[i], records[i][3])
                    for i in range(len(records))
                ]

            students_list = list(students_data.values())
            all_skills = set()
            for records in students_list:
                for record in records:
                    all_skills.add(record[0])
            skills_list = sorted(list(all_skills))

            print(f"Total students: {len(students_list)}, Total skills: {len(skills_list)}")
            print(f"Total interactions: {sum(len(s) for s in students_list)}")

            return students_list, skills_list

        except Exception as e:
            print(f"Error processing data: {e}")
            return [], []

    def get_q_qa(self, students, train_skills, num_skills):
        q_list, qa_list = [], []
        skill_map = {s: i + 1 for i, s in enumerate(train_skills)}
        for seq in students:
            q_seq, qa_seq = [], []
            for record in seq:
                skill_id = record[0]
                correct = record[1]
                q_enc = skill_map.get(skill_id, 0)  # 0表示未知知识点
                qa_enc = q_enc + num_skills * correct if q_enc != 0 else 0
                q_seq.append(q_enc)
                qa_seq.append(qa_enc)
            q_list.append(q_seq)
            qa_list.append(qa_seq)
        return self._pad_sequences(q_list, np.int32), self._pad_sequences(qa_list, np.int32)

    def process_time_intervals(self, students, scaler=None):
        all_intervals = []
        for s in students:
            intervals = [record[2] for record in s]
            all_intervals.extend(intervals)

        if scaler is None:
            log_intervals = np.log1p(np.array(all_intervals))
            mean = log_intervals.mean() if len(log_intervals) > 0 else 0
            std = log_intervals.std() + 1e-8 if len(log_intervals) > 0 else 1
            scaler = (mean, std)

        time_data = []
        for s in students:
            intervals = [record[2] for record in s]
            log_intervals = np.log1p(np.array(intervals))
            normalized = (log_intervals - scaler[0]) / scaler[1]
            padded = self._pad_sequences([normalized], np.float32)[0]
            time_data.append(padded)
        return np.array(time_data), scaler

    def train_irt_on_fold(self, train_students):
        irt_data = []
        problem_ids = []
        user_ids = []

        for user_idx, s in enumerate(train_students):
            user_id = user_idx
            user_ids.append(user_id)
            for inter in s:
                pid = inter[3]
                correct = inter[1]
                problem_ids.append(pid)
                irt_data.append((user_id, pid, correct))

        unique_problems = list(set(problem_ids))
        problem_map = {p: i for i, p in enumerate(unique_problems)}
        num_items = len(unique_problems)

        unique_users = list(set(user_ids))
        user_map = {u: i for i, u in enumerate(unique_users)}
        num_subjects = len(unique_users)

        processed_data = [
            (user_map[user_id], problem_map[pid], correct)
            for user_id, pid, correct in irt_data
        ]

        model = TwoPL(
            num_items=num_items,
            num_subjects=num_subjects,
            max_iter=50,
            tol=1e-5
        )

        model.fit(processed_data)
        item_params = model.get_item_parameters()
        return {
            p: (item_params['difficulty'][i], item_params['discrimination'][i])
            for p, i in problem_map.items()
        }

    def get_irt_features(self, students, irt_params):
        diff_list, disc_list = [], []
        for seq in students:
            diff_seq, disc_seq = [], []
            for record in seq:
                pid = record[3]
                diff, disc = 0.0, 0.0
                if pid in irt_params:
                    diff, disc = irt_params[pid]
                diff_seq.append(diff)
                disc_seq.append(disc)
            diff_list.append(diff_seq)
            disc_list.append(disc_seq)
        return (self._pad_sequences(diff_list, np.float32),
                self._pad_sequences(disc_list, np.float32))

    def _pad_sequences(self, sequences, dtype):
        padded = np.zeros((len(sequences), self.seqlen), dtype=dtype)
        for i, seq in enumerate(sequences):
            padded[i, :len(seq)] = seq[:self.seqlen]
        return padded

    def get_processed_data_with_student_kfold(self, file_name, n_splits=5, force_reprocess=False):
        """使用学生级别的K-Fold划分数据"""
        cache_file = self.get_cache_file_path(file_name + "_student_kfold")

        if not force_reprocess and os.path.exists(cache_file):
            print(f"Loading student-level K-Fold data from {cache_file}")
            with open(cache_file, "rb") as f:
                return pickle.load(f)

        print("Processing data with Student-level K-Fold...")

        # 加载所有学生数据
        all_students, all_skills = self.load_all_students_data(file_name)

        if not all_students:
            print("Error: No data loaded!")
            return []

        # 创建学生ID列表（用于GroupKFold）
        student_ids = list(range(len(all_students)))

        # 使用GroupKFold确保同一个学生的所有数据在同一个fold中
        group_kfold = GroupKFold(n_splits=n_splits)

        all_fold_data = []

        for fold_idx, (train_idx, test_idx) in enumerate(group_kfold.split(all_students, groups=student_ids)):
            print(f"Processing fold {fold_idx + 1}/{n_splits}")

            # 获取训练集和测试集学生
            train_students = [all_students[i] for i in train_idx]
            test_students = [all_students[i] for i in test_idx]

            # 从训练集中获取所有知识点
            train_skills = set()
            for student in train_students:
                for record in student:
                    train_skills.add(record[0])
            train_skills = sorted(list(train_skills))
            num_skills = len(train_skills) + 1  # +1 for padding/unknown

            print(f"Fold {fold_idx + 1}: {len(train_students)} train students, {len(test_students)} test students")
            print(f"Training skills: {len(train_skills)}")

            # 调整序列长度
            train_students_adj = self.max_len_adjust(train_students, self.seqlen)
            test_students_adj = self.max_len_adjust(test_students, self.seqlen)

            # 获取Q和QA序列
            train_q, train_qa = self.get_q_qa(train_students_adj, train_skills, num_skills)
            test_q, test_qa = self.get_q_qa(test_students_adj, train_skills, num_skills)

            # 处理时间间隔（基于训练集计算scaler）
            train_time, time_scaler = self.process_time_intervals(train_students_adj)
            test_time, _ = self.process_time_intervals(test_students_adj, scaler=time_scaler)

            # 处理IRT特征（基于训练集训练IRT模型）
            train_irt_params = self.train_irt_on_fold(train_students_adj)
            train_diff, train_disc = self.get_irt_features(train_students_adj, train_irt_params)
            test_diff, test_disc = self.get_irt_features(test_students_adj, train_irt_params)

            fold_data = (
                (train_q, train_qa, train_time, train_diff, train_disc),
                (test_q, test_qa, test_time, test_diff, test_disc)
            )

            all_fold_data.append(fold_data)

        # 保存处理后的数据
        with open(cache_file, "wb") as f:
            pickle.dump(all_fold_data, f)

        print(f"Student-level K-Fold data saved to {cache_file}")

        # 打印统计信息
        total_train_interactions = sum([len(train_data[0]) for train_data, _ in all_fold_data]) / n_splits
        total_test_interactions = sum([len(test_data[0]) for _, test_data in all_fold_data]) / n_splits
        print(f"Average train students per fold: {len(all_students) / n_splits:.0f}")
        print(f"Average train interactions per fold: {total_train_interactions:.0f}")
        print(f"Average test interactions per fold: {total_test_interactions:.0f}")

        return all_fold_data

    def get_processed_data(self, file_name, force_reprocess=False):
        return self.get_processed_data_with_student_kfold(file_name, force_reprocess=force_reprocess)
