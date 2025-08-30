
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np  # 用于数值计算，如矩阵运算、数学函数等
from sklearn.model_selection import train_test_split  # 用于将数据集分割为训练集和测试集
from tensorflow.keras.layers import Embedding, Flatten, Dense, Input, Concatenate  # Keras层，用于构建神经网络
from tensorflow.keras.models import Model  # 用于定义和构建深度学习模型
from tensorflow.keras.optimizers import Adam  # 优化算法，用于训练模型


plt.rcParams['font.sans-serif']=['SimHei'] #用来正常显示中文标签
plt.rcParams['axes.unicode_minus']=False #用来正常显示负号 #有中文出现的情况，需要u'内容'


# 读取评分数据
columns = ['user_id', 'item_id', 'rating', 'timestamp']  # 定义数据列名
ratings = pd.read_csv('u.data', sep='\t', names=columns, encoding='latin-1')  # 读取制表符分隔的评分数据

# 读取电影信息
movies = pd.read_csv('u.item', sep='|', encoding='latin-1', header=None)  # 读取竖线分隔的电影信息
movies.columns = ["movie_id", "movie_title", "release_date", "video_release_date", "IMDb_URL"] + \
                 ["unknown", "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime", "Documentary",
                  "Drama", "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller",
                  "War", "Western"]  # 设置电影信息的列名

# 读取用户信息
users = pd.read_csv('u.user', sep='|', encoding='latin-1', header=None)  # 读取竖线分隔的用户信息
users.columns = ["user_id", "age", "gender", "occupation", "zip_code"]  # 设置用户信息的列名

# 数据合并
full_data = ratings.merge(users, on='user_id', how='left')  # 将评分数据和用户信息通过user_id合并
full_data = full_data.merge(movies, left_on='item_id', right_on='movie_id', how='left')  # 将合并后的数据与电影信息通过item_id合并

# -------------------- 第三部分：数据预处理 --------------------


# 提取用户ID和电影ID的唯一值
num_users = full_data['user_id'].nunique()  # 获取唯一用户的数量
num_movies = full_data['item_id'].nunique()  # 获取唯一电影的数量

# 将用户ID和电影ID映射到连续的整数范围
user_id_map = {user_id: idx for idx, user_id in enumerate(full_data['user_id'].unique())}  # 创建用户ID到连续整数的映射
movie_id_map = {movie_id: idx for idx, movie_id in enumerate(full_data['item_id'].unique())}  # 创建电影ID到连续整数的映射

full_data['user_id'] = full_data['user_id'].map(user_id_map)  # 将用户ID映射为连续整数
full_data['item_id'] = full_data['item_id'].map(movie_id_map)  # 将电影ID映射为连续整数

# 分割数据集为训练集和测试集
train_data, test_data = train_test_split(full_data, test_size=0.2, random_state=42)  # 将数据集分为训练集和测试集，测试集占20%

# 提取训练和测试数据
train_user_ids = train_data['user_id'].values  # 训练集中的用户ID
train_movie_ids = train_data['item_id'].values  # 训练集中的电影ID
train_ratings = train_data['rating'].values  # 训练集中的评分

test_user_ids = test_data['user_id'].values  # 测试集中的用户ID
test_movie_ids = test_data['item_id'].values  # 测试集中的电影ID
test_ratings = test_data['rating'].values  # 测试集中的评分

# -------------------- 第四部分：定义深度神经网络模型 --------------------
# 定义用户和电影的嵌入维度
embedding_dim = 50  # 嵌入向量的维度

# 输入层
user_input = Input(shape=(1,))  # 用户ID的输入层，标量
movie_input = Input(shape=(1,))  # 电影ID的输入层

# 嵌入层
user_embedding = Embedding(input_dim=num_users, output_dim=embedding_dim)(user_input)  # 用户ID的嵌入层
movie_embedding = Embedding(input_dim=num_movies, output_dim=embedding_dim)(movie_input)  # 电影ID的嵌入层

# 展平嵌入向量
user_flatten = Flatten()(user_embedding)  # 将用户嵌入向量展平为一维
movie_flatten = Flatten()(movie_embedding)  # 将电影嵌入向量展平为一维

# 合并用户和电影的嵌入向量
concat = Concatenate()([user_flatten, movie_flatten])  # 将用户和电影的嵌入向量合并为一个向量

# 全连接层
dense = Dense(128, activation='relu')(concat)  # 全连接层，128个神经元，激活函数为ReLU
output = Dense(1)(dense)  # 输出层，1个神经元，用于预测评分

# 构建模型
model = Model(inputs=[user_input, movie_input], outputs=output)  # 定义模型的输入和输出
model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')  # 编译模型，使用Adam优化器和均方误差损失函数

# 打印模型结构
model.summary()  # 打印模型的结构和参数数量

# -------------------- 第五部分：训练模型 --------------------
# 训练模型
history = model.fit(
    [train_user_ids, train_movie_ids],  # 输入数据：用户ID和电影ID
    train_ratings,  # 目标数据：评分
    batch_size=64,  # 每次训练使用64个样本
    epochs=10,  # 训练10轮
    validation_data=([test_user_ids, test_movie_ids], test_ratings)  # 验证数据：测试集的用户ID、电影ID和评分
)

# -------------------- 第六部分：评估模型 --------------------
# 在测试集上评估模型
test_loss = model.evaluate([test_user_ids, test_movie_ids], test_ratings)  # 计算测试集上的损失（MSE）
print(f"测试集上的损失（MSE）: {test_loss}")

# 预测评分
predictions = model.predict([test_user_ids, test_movie_ids])  # 预测测试集的评分

# 计算RMSE
rmse = np.sqrt(np.mean((predictions.flatten() - test_ratings) ** 2))  # 计算预测评分和真实评分之间的均方根误差（RMSE）
print(f"测试集上的RMSE: {rmse}")

# -------------------- 第七部分：可视化训练过程 --------------------

# 绘制训练和验证损失曲线
plt.plot(history.history['loss'], label='训练损失')  # 绘制训练集损失曲线
plt.plot(history.history['val_loss'], label='验证损失')  # 绘制验证集损失曲线
plt.xlabel('Epoch')  # X轴标签：训练轮数
plt.ylabel('损失 (MSE)')  # Y轴标签：损失值（MSE）
plt.title('训练和验证损失曲线')  # 图表标题
plt.legend()  # 显示图例
plt.show()  # 显示图表