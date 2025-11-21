import pandas as pd
import numpy as np
from scipy.optimize import minimize
import time
from collections import defaultdict


class TwoPL:
    def __init__(self, num_items, num_subjects, max_iter=100, tol=1e-4):
        self.num_items = num_items
        self.num_subjects = num_subjects
        self.max_iter = max_iter
        self.tol = tol

        self.a = np.random.normal(0.5, 0.2, num_items)          # discrimination
        self.b = np.random.normal(0, 1, num_items)              # difficult
        self.theta = np.random.normal(0, 1, num_subjects)       # ability

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-np.clip(x, -20, 20)))

    def _neg_log_likelihood_theta(self, theta, a_values, b_values, responses):
        """计算单个被试的负对数似然"""
        logits = a_values * (theta - b_values)
        p = self.sigmoid(logits)
        return -np.sum(responses * np.log(p + 1e-10) + (1 - responses) * np.log(1 - p + 1e-10))

    def _neg_log_likelihood_item(self, params, theta_values, responses):
        """计算单个题目的负对数似然"""
        a, b = params
        if a <= 0:
            return 1e10
        logits = a * (theta_values - b)
        p = self.sigmoid(logits)
        return -np.sum(responses * np.log(p + 1e-10) + (1 - responses) * np.log(1 - p + 1e-10))

    def _e_step(self, responses, subjects, items):
        """
        E步：估计被试能力
        """
        subject_data = defaultdict(lambda: {'items': [], 'responses': []})
        for s, i, r in zip(subjects, items, responses):
            subject_data[s]['items'].append(i)
            subject_data[s]['responses'].append(r)

        for s in range(self.num_subjects):
            if s not in subject_data or len(subject_data[s]['responses']) == 0:
                continue

            item_indices = subject_data[s]['items']
            s_responses = np.array(subject_data[s]['responses'])
            a_values = self.a[item_indices]
            b_values = self.b[item_indices]

            result = minimize(
                self._neg_log_likelihood_theta,
                x0=self.theta[s],
                args=(a_values, b_values, s_responses),
                method='L-BFGS-B',
                options={'maxiter': 50}
            )
            if result.success:
                self.theta[s] = result.x[0]

    def _m_step(self, responses, subjects, items):
        """M步：更新题目参数"""
        # 按题目组织数据
        item_data = defaultdict(lambda: {'subjects': [], 'responses': []})
        for s, i, r in zip(subjects, items, responses):
            item_data[i]['subjects'].append(s)
            item_data[i]['responses'].append(r)

        for i in range(self.num_items):
            if i not in item_data or len(item_data[i]['responses']) == 0:
                continue

            subject_indices = item_data[i]['subjects']
            i_responses = np.array(item_data[i]['responses'])
            theta_values = self.theta[subject_indices]

            result = minimize(
                self._neg_log_likelihood_item,
                x0=[self.a[i], self.b[i]],
                args=(theta_values, i_responses),
                method='L-BFGS-B',
                bounds=[(1e-5, 5), (-5, 5)],
                options={'maxiter': 50}
            )

            if result.success:
                self.a[i], self.b[i] = result.x

    def _compute_log_likelihood(self, responses, subjects, items):
        logits = self.a[items] * (self.theta[subjects] - self.b[items])
        p = self.sigmoid(logits)
        log_lik = responses * np.log(p + 1e-10) + (1 - responses) * np.log(1 - p + 1e-10)
        return np.sum(log_lik)

    def fit(self, data):
        subjects = np.array([d[0] for d in data], dtype=int)
        items = np.array([d[1] for d in data], dtype=int)
        responses = np.array([d[2] for d in data], dtype=int)

        print(f"num of data: {len(responses)}")
        start_time = time.time()

        prev_log_lik = -np.inf
        for iter in range(self.max_iter):
            iter_start = time.time()
            # E
            self._e_step(responses, subjects, items)
            # M
            self._m_step(responses, subjects, items)

            current_log_lik = self._compute_log_likelihood(responses, subjects, items)

            if abs(current_log_lik - prev_log_lik) < self.tol:
                print(f"收敛于第 {iter + 1} 次迭代，总耗时 {time.time() - start_time:.2f} 秒")
                break

            prev_log_lik = current_log_lik
            iter_time = time.time() - iter_start

            if (iter + 1) % 1 == 0:
                print(f"迭代 {iter + 1}/{self.max_iter}，似然值: {current_log_lik:.2f}，本轮耗时: {iter_time:.2f} 秒")

            if iter == self.max_iter - 1:
                print(f"达到最大迭代次数 {self.max_iter}，总耗时 {time.time() - start_time:.2f} 秒")

    def get_item_parameters(self):
        return {"discrimination": self.a, "difficulty": self.b}


def prepare_data(raw_data_path, min_records_per_user=5, min_records_per_item=5):
    df = pd.read_csv(raw_data_path, encoding='ISO-8859-1', low_memory=False)
    irt_data = df[['user_id', 'problem_id', 'correct']].dropna()

    # too little data filtering
    user_counts = irt_data['user_id'].value_counts()
    valid_users = user_counts[user_counts >= min_records_per_user].index
    irt_data = irt_data[irt_data['user_id'].isin(valid_users)]

    item_counts = irt_data['problem_id'].value_counts()
    valid_items = item_counts[item_counts >= min_records_per_item].index
    irt_data = irt_data[irt_data['problem_id'].isin(valid_items)]

    user_map = {id: idx for idx, id in enumerate(irt_data['user_id'].unique())}
    problem_map = {id: idx for idx, id in enumerate(irt_data['problem_id'].unique())}

    irt_data['student_id'] = irt_data['user_id'].map(user_map)
    irt_data['item_id'] = irt_data['problem_id'].map(problem_map)
    irt_data['response'] = irt_data['correct'].astype(int)

    print(f"num of students: {len(user_map)}")
    print(f"num of questions: {len(problem_map)}")
    print(f"total: {len(irt_data)}")

    return irt_data, user_map, problem_map


if __name__ == "__main__":
    irt_data, user_map, problem_map = prepare_data("data/assist2009_raw/skill_builder_data_corrected.csv")

    model = TwoPL(
        num_items=len(problem_map),
        num_subjects=len(user_map),
        max_iter=50,
        tol=1E-5
    )

    training_data = irt_data[['student_id', 'item_id', 'response']].values.tolist()
    model.fit(training_data)

    item_params = model.get_item_parameters()
    results = pd.DataFrame([
        {
            'problem_id': problem_id,
            'discrimination': item_params['discrimination'][item_id],
            'difficulty': item_params['difficulty'][item_id]
        }
        for item_id, problem_id in enumerate(problem_map.keys())
    ])

    results.to_csv('irt_params.csv', index=False)
    print("finished!!!!")
    # print(results.head())

