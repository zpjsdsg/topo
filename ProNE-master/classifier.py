"""
ProNE 项目 - 分类器模块
=============================
该模块实现了一个基于节点嵌入向量的分类器，用于对网络中的节点进行多标签分类任务。
主要功能包括：
1. 加载预训练的节点嵌入向量
2. 加载节点的标签信息
3. 使用逻辑回归分类器进行多标签分类评估
4. 计算F1分数等评估指标
"""

import argparse  # 命令行参数解析
import numpy as np  # 数值计算库
from sklearn.multiclass import OneVsRestClassifier  # One-vs-Rest多类分类策略
from sklearn.linear_model import LogisticRegression  # 逻辑回归分类器
from sklearn.metrics import f1_score  # F1分数计算函数
from scipy.io import loadmat  # Matlab格式文件读取
from sklearn.utils import shuffle as skshuffle  # 数据打乱函数
from gensim.models import Word2Vec, KeyedVectors  # Word2Vec和预训练向量加载
from collections import defaultdict  # 默认字典数据结构
from scipy import sparse  # 稀疏矩阵操作
import warnings  # 警告模块
warnings.filterwarnings("ignore")  # 忽略所有警告信息
import sys  # 系统模块

class TopKRanker(OneVsRestClassifier):
    """
    自定义的Top-K排名分类器
    继承自OneVsRestClassifier，实现多标签分类中的Top-K预测策略。
    对于每个样本，只预测概率最高的K个标签，其中K由每个样本的实际标签数决定。
    """
    
    def predict(self, X, top_k_list):
        """
        进行Top-K预测
        
        参数：
            X: 输入特征矩阵，形状为 (样本数, 特征维度)
            top_k_list: 列表，指定每个样本预测的标签数，长度等于样本数
        
        返回：
            all_labels: 稀疏矩阵，形状为 (样本数, 类别数)，其中1表示预测的标签
        """
        assert X.shape[0] == len(top_k_list)  # 验证样本数与top_k_list长度一致
        
        # 获取所有类别的概率预测
        probs = np.asarray(super(TopKRanker, self).predict_proba(X))
        
        # 初始化稀疏矩阵存储预测标签
        all_labels = sparse.lil_matrix(probs.shape)
        
        # 对每个样本进行Top-K预测
        for i, k in enumerate(top_k_list):
            # 获取第i个样本的概率分布
            probs_ = probs[i, :]
            # 获取概率最高的K个类别索引，转换为标签
            labels = self.classes_[probs_.argsort()[-k:]].tolist()
            # 将预测的标签标记为1
            for label in labels:
                all_labels[i, label] = 1
        
        return all_labels


def load_embeddings(embeddings_file):
    """
    从Word2Vec格式文件加载节点嵌入向量
    
    参数：
        embeddings_file: 嵌入向量文件路径（Word2Vec格式）
    
    返回：
        features_matrix: numpy数组，形状为 (节点数, 嵌入维度)，包含所有节点的嵌入向量
    """
    # 使用Gensim加载Word2Vec格式的嵌入文件
    model = KeyedVectors.load_word2vec_format(embeddings_file, binary=False)
    
    # 按顺序提取所有节点的嵌入向量
    # 注：index_to_key替代旧版本的index2word属性
    features_matrix = np.asarray([model[str(node)] for node in range(len(model.index_to_key))])
    
    return features_matrix


def load_labels(labels_file, nodesize):
    """
    从标签文件加载节点标签信息
    
    文件格式：每一行包含具有相同标签的所有节点ID（Tab键分隔）
    例如：第i行包含所有具有标签i的节点ID
    
    参数：
        labels_file: 标签文件路径
        nodesize: 网络中的节点总数
    
    返回：
        label: 稀疏矩阵，形状为 (节点数, 标签数)，其中1表示节点拥有该标签
    """
    with open(labels_file) as f:
        context = f.readlines()
        print('class number: ', len(context))  # 打印标签类别数
        
        # 初始化稀疏矩阵：行表示节点，列表示标签
        label = sparse.lil_matrix((nodesize, len(context)))
        
        # 遍历每个标签
        for i, line in enumerate(context):
            # 将一行中的节点ID转换为整数列表
            line = map(int, line.strip().split('\t'))
            # 标记该标签下的所有节点
            for node in line:
                label[node, i] = 1
    
    return label


def evaluate():
    """
    主评估函数 - 评估节点嵌入在多标签分类任务中的性能
    
    工作流程：
    1. 加载节点嵌入向量和标签信息
    2. 多次随机打乱数据以获得更可靠的结果
    3. 在不同的训练比例（10%-90%）下进行分类
    4. 使用逻辑回归分类器进行Top-K多标签分类
    5. 计算并输出不同训练比例下的平均F1分数
    """
    # 解析命令行参数
    args = parse_args()
    
    # 加载节点嵌入向量
    features_matrix = load_embeddings(args.emb)
    print(features_matrix.shape)
    
    # 获取节点总数（嵌入矩阵的行数）
    nodesize = features_matrix.shape[0]
    
    # 加载节点标签矩阵
    label_matrix = load_labels(args.label, nodesize)
    
    # 获取随机打乱的次数
    number_shuffles = args.shuffle
    
    # 执行多次数据打乱，增加结果的鲁棒性
    shuffles = []
    for x in range(number_shuffles):
        # 将特征矩阵和标签矩阵同时打乱
        shuffles.append(skshuffle(features_matrix, label_matrix))

    # 用字典存储各个训练比例下的所有结果
    all_results = defaultdict(list)

    # 定义不同的训练数据比例
    training_percents = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    
    # 对每个训练比例进行多次实验
    for train_percent in training_percents:
        # 对每次打乱的数据进行分类
        for shuf in shuffles:
            X, y = shuf  # 获取打乱后的特征和标签
            
            # 计算训练集的大小
            training_size = int(train_percent * nodesize)

            # 分割训练集
            X_train = X[:training_size, :]
            y_train = y[:training_size, :]

            # 分割测试集
            X_test = X[training_size:, :]
            y_test = y[training_size:, :]

            # 创建并训练Top-K分类器（基于逻辑回归）
            clf = TopKRanker(LogisticRegression())
            clf.fit(X_train, y_train)

            # 计算每个测试样本应该预测的标签数（基于该样本的实际标签数）
            top_k_list = list(map(int, y_test.sum(axis=1).T.tolist()[0]))
            
            # 进行预测
            preds = clf.predict(X_test, top_k_list)

            # 计算多种F1分数指标
            results = {}
            averages = ["micro", "macro", "samples", "weighted"]
            for average in averages:
                results[average] = f1_score(y_test, preds, average=average)

            # 保存此次实验的结果
            all_results[train_percent].append(results)
    
    # 输出结果汇总
    print('Results, using embeddings of dimensionality', X.shape[1])
    print('-------------------')
    print('Train percent:', 'average f1-score')
    
    # 计算并输出每个训练比例下的平均F1分数
    for train_percent in sorted(all_results.keys()):
        av = 0  # 累计F1分数
        stder = np.ones(number_shuffles)  # 存储标准差数据
        i = 0
        
        # 计算该训练比例下所有实验的平均F1分数
        for x in all_results[train_percent]:
            stder[i] = x["micro"]  # 存储micro F1分数
            i += 1
            av += x["micro"]  # 累加F1分数
        
        # 计算平均值
        av /= number_shuffles
        print(train_percent, ":", av)


def parse_args():
    """
    解析命令行参数
    
    支持的参数：
        -label: 标签文件路径（默认：data/PPI.cmty）
        -emb: 节点嵌入向量文件路径（默认：emb/PPI.emb）
        -shuffle: 随机打乱数据的次数（默认：10次）
    
    返回：
        args: 包含所有参数的对象
    """
    parser = argparse.ArgumentParser(description="Community Discover.")
    
    # 标签文件路径参数
    parser.add_argument('-label', nargs='?', default='data/PPI.cmty',
                        help='Input label file path')
    
    # 嵌入向量文件路径参数
    parser.add_argument('-emb', nargs='?', default='emb/PPI.emb',
                        help='embeddings file path')
    
    # 随机打乱次数参数
    parser.add_argument('-shuffle', type=int, default=10,
                        help='number of shuffle')
    
    return parser.parse_args()


# 主程序入口
if __name__ == '__main__':
    # 执行评估函数
    evaluate()
