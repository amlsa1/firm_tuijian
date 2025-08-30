# -------------------- 第一部分：导入必要的库 --------------------
import pandas as pd
import numpy as np
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error

# -------------------- 第二部分：数据读取与整合 --------------------
columns = ['user_id', 'item_id', 'rating', 'timestamp']
ratings = pd.read_csv('u.data', sep='\t', names=columns, encoding='latin-1')

# 过滤评分数据，只保留高评分（假设评分>=4为喜欢）
ratings['liked'] = ratings['rating'].apply(lambda x: 1 if x >= 4 else 0)

# 过滤低频用户和电影
user_counts = ratings['user_id'].value_counts()
active_users = user_counts[user_counts >= 20].index  # 只保留评分次数 >= 20 的用户
ratings_filtered = ratings[ratings['user_id'].isin(active_users)]

movie_counts = ratings['item_id'].value_counts()
popular_movies = movie_counts[movie_counts >= 20].index  # 只保留评分次数 >= 20 的电影
ratings_filtered = ratings_filtered[ratings_filtered['item_id'].isin(popular_movies)]

# 创建用户-电影矩阵
user_movie_matrix = ratings_filtered.pivot_table(index='user_id', columns='item_id', values='liked', fill_value=0)
user_movie_matrix = user_movie_matrix.astype(bool)  # 转换为布尔型

# -------------------- 第三部分：关联规则挖掘 --------------------
# 使用 FP-Growth 算法
frequent_itemsets = fpgrowth(user_movie_matrix, min_support=0.01, use_colnames=True)

# 生成关联规则
rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.0)
rules = rules.sort_values(by='lift', ascending=False)

# 展示前10条关联规则
print("\n关联规则（前10条）：")
print(rules.head(10))


# -------------------- 第四部分：推荐生成 --------------------
def generate_recommendations(user_id, rules, user_movie_matrix, top_n=5):
    liked_movies = user_movie_matrix.loc[user_id][user_movie_matrix.loc[user_id] == 1].index
    recommendations = []

    for _, rule in rules.iterrows():
        antecedents = rule['antecedents']
        consequents = rule['consequents']

        if antecedents.issubset(liked_movies):
            recommendations.extend(list(consequents))

    return list(set(recommendations))[:top_n]


# 示例：为用户1生成推荐
user_id = 1
recommendations = generate_recommendations(user_id, rules, user_movie_matrix)
print(f"\n为用户 {user_id} 生成的推荐电影：")
print(recommendations)

# -------------------- 第五部分：评估推荐效果 --------------------
train_data, test_data = train_test_split(ratings_filtered, test_size=0.2, random_state=42)

# 在训练集上重新生成关联规则
train_matrix = train_data.pivot_table(index='user_id', columns='item_id', values='liked', fill_value=0)
train_matrix = train_matrix.astype(bool)
frequent_itemsets_train = fpgrowth(train_matrix, min_support=0.01, use_colnames=True)
rules_train = association_rules(frequent_itemsets_train, metric="lift", min_threshold=1.0)


# 在测试集上评估推荐效果
def evaluate_recommendations(test_data, rules, user_movie_matrix):
    y_true = []
    y_pred = []

    for user_id in test_data['user_id'].unique():
        actual_liked = test_data[(test_data['user_id'] == user_id) & (test_data['liked'] == 1)]['item_id'].tolist()
        recommended = generate_recommendations(user_id, rules, user_movie_matrix)

        if len(actual_liked) > 0:
            y_true.append(actual_liked)
            y_pred.append(recommended)

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)

    return rmse, mae


# 评估模型
rmse, mae = evaluate_recommendations(test_data, rules_train, train_matrix)
print(f"\n模型评估结果：")
print(f"RMSE: {rmse}")
print(f"MAE: {mae}")