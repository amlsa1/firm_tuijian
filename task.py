"""
电影推荐系统实现流程：
1. 数据整合 -> 2. 数据清洗 -> 3. 定义算法 -> 4. 交叉验证 -> 5. 结果分析
"""
# -------------------- 第一部分：导入必要的库 --------------------
import pandas as pd  # 数据处理神器，用于读取和操作表格数据
import numpy as np  # 数值计算库，处理矩阵和数学运算
import matplotlib.pyplot as plt  # 画图工具，用于可视化结果
import time  # 计算程序运行时间
from surprise import Dataset, Reader, accuracy, KNNWithMeans  # 推荐系统专用库
from surprise.model_selection import KFold  # 用于数据分割的交叉验证


# -------------------- 第二部分：数据读取与整合 --------------------
# 读取评分数据（核心数据：谁给什么电影打了多少分）
columns = ['user_id', 'item_id', 'rating', 'timestamp']  # 定义数据列名
ratings = pd.read_csv('u.data', sep='\t', names=columns, encoding='latin-1')  # 读取制表符分隔的数据

# 读取电影信息（包含电影的基本信息和类型标签）
# 注意：原始数据没有列名，需要手动指定
movies = pd.read_csv('u.item', sep='|', encoding='latin-1', header=None)
# 给电影数据设置易懂的列名：前5列是基本信息，后面19列是电影类型（0/1表示是否属于该类型）
movies.columns = ["movie_id", "movie_title", "release_date", "video_release_date", "IMDb_URL"] + \
                 ["unknown", "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime", "Documentary",
                  "Drama", "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller",
                  "War", "Western"]

# 读取用户信息（用户的年龄、性别等人口统计学数据）
users = pd.read_csv('u.user', sep='|', encoding='latin-1', header=None)
users.columns = ["user_id", "age", "gender", "occupation", "zip_code"]  # 用户信息列名

# 读取电影类型信息（类型名称与ID的对应关系）
genres = pd.read_csv('u.genre', sep='|', encoding='latin-1', header=None)
genres.columns = ["genre", "genre_id"]  # 两列：类型名称和对应的ID

# ----------- 数据合并：把分散在不同文件中的数据拼成一张大表 -----------
# 将电影类型名称合并到电影信息中（通过genre_id匹配）
movies_with_genres = movies.merge(
    genres,
    left_on="movie_id",  # 左边表（movies）用movie_id列
    right_on="genre_id",  # 右边表（genres）用genre_id列
    how="left"  # 左连接，保留所有电影信息
)

# 将用户信息合并到评分数据中（通过user_id关联）
ratings_with_user_info = ratings.merge(
    users,
    on="user_id",  # 共同列是user_id
    how="left"  # 左连接，保留所有评分记录
)

# 最后将电影信息合并到完整数据中（通过item_id和movie_id关联）
full_data = ratings_with_user_info.merge(
    movies_with_genres,
    left_on="item_id",  # 左边表（评分数据）中的电影ID列
    right_on="movie_id",  # 右边表（电影信息）中的电影ID列
    how="left"  # 左连接，保留所有评分记录
)

# 展示合并后的数据样例（前5行）
print("\n整合后的数据集（前5行）：")
print(full_data.head())  # 查看数据结构，确认合并正确

# -------------------- 第三部分：数据预处理 --------------------
# 检查数据质量：是否有缺失值？
print("\n缺失值检查：")
print(full_data.isnull().sum())  # 如果某列有缺失值，需要处理（这里假设数据完整）

# 分析评分分布：了解用户评分习惯
print("\n评分分布统计：")
print(full_data['rating'].value_counts())  # 例如：大部分评分是3-5分说明用户倾向于打高分

# -------------------- 第四部分：定义推荐算法 --------------------
# 两种经典推荐算法的配置
algorithms = {
    # 基于用户的协同过滤（找相似用户）
    "User-Based CF": KNNWithMeans(
        k=50,  # 考虑最相似的50个用户，k太小：可能无法捕捉到足够的相似用户，导致推荐不准确。
               # k太大：计算量增加，可能引入不相关的用户，降低推荐质量。
        sim_options={
            'name': 'cosine',  # 使用余弦相似度计算用户相似度，值越接近1，表示用户兴趣越相似。
            'user_based': True  # True表示用户相似度，False表示物品相似度
        },
        verbose=False  # 不显示训练过程信息
    ),

    # 基于物品的协同过滤（找相似电影）
    "Item-Based CF": KNNWithMeans(
        k=50, # 考虑最相似的50个物品
        sim_options={
            'name': 'cosine', # 使用余弦相似度计算物品相似度
            'user_based': False  # 这里计算物品相似度
        },
        verbose=False
    )
}

# -------------------- 第五部分：交叉验证评估算法 --------------------
# 准备数据：转换为Surprise库需要的格式
reader = Reader(rating_scale=(1, 5))  # 明确评分范围是1-5分
# 只保留三列重要数据：用户ID、物品ID、评分
data = Dataset.load_from_df(ratings[['user_id', 'item_id', 'rating']], reader)

# 设置交叉验证：把数据分成5份，轮流用其中4份训练，1份测试
kf = KFold(n_splits=5,  # 分成5份
           random_state=42,  # 随机种子（保证每次分割结果相同）
           shuffle=True)  # 先打乱数据顺序

# 初始化结果存储字典
results = {}

# 逐个测试每个算法
for algo_name, algo in algorithms.items():
    print(f"\n正在评估算法: {algo_name}")

    # 初始化指标列表
    rmse_list = []  # 均方根误差
    mae_list = []  # 平均绝对误差
    fit_time_list = []  # 训练耗时
    test_time_list = []  # 测试耗时

    # 进行5折交叉验证
    for trainset, testset in kf.split(data):
        # 训练阶段计时
        start_fit = time.time()
        algo.fit(trainset)  # 在训练集上训练模型
        fit_time_list.append(time.time() - start_fit)

        # 测试阶段计时
        start_test = time.time()
        predictions = algo.test(testset)  # 在测试集上预测评分
        test_time_list.append(time.time() - start_test)

        # 计算评估指标
        rmse_list.append(accuracy.rmse(predictions, verbose=False))  # 静默模式计算RMSE
        mae_list.append(accuracy.mae(predictions, verbose=False))  # 计算MAE

    # 存储平均结果
    results[algo_name] = {
        'RMSE': np.mean(rmse_list),  # RMSE平均值
        'MAE': np.mean(mae_list),  # MAE平均值
        'Fit Time': np.mean(fit_time_list),  # 平均训练时间
        'Test Time': np.mean(test_time_list)  # 平均测试时间
    }

# -------------------- 第六部分：结果展示 --------------------
# 将结果字典转换为表格形式
print("\n算法性能对比:")
results_df = pd.DataFrame(results).T  # 转置使算法作为行
print(results_df[['RMSE', 'MAE', 'Fit Time', 'Test Time']])

