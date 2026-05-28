import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from math import sqrt
import argparse
import json
import random
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, Dataset, random_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import time
from datetime import datetime
from imblearn.combine import SMOTEENN
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import EditedNearestNeighbours




def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='深度学习模型训练系统')

    # 数据文件参数
    parser.add_argument('--data_file', type=str, default="data_2017plus.csv",
                        help='原始数据文件路径')
    parser.add_argument('--data_file_with_embedding', type=str,
                        default="data_2017plus_with_embedding_withoutNaN.csv",
                        help='包含embedding的数据文件路径')

    # 模型配置参数
    parser.add_argument('--use_embedding_fusion', action='store_true', default=False,
                        help='是否使用embedding融合')
    parser.add_argument('--use_model', type=str, default="CCL",
                        choices=["LSTM", "AttentionLSTM", "Informer", "InformerLSTM", "Base_LSTM",
                                 "Informer_Fusion_LSTM", "Encoder_Fusion_LSTM", "SingleEncoder_Fusion_LSTM", "CCL"],
                        help='使用的模型类型')
    parser.add_argument('--fusion_method', type=str, default="CCL_FUSION",
                        choices=["attention", "reverse_attention", "co_attention", "concat", "add", "attention_add",
                                 "CCL_FUSION"],
                        help='embedding融合方式')

    # Attention融合参数
    parser.add_argument('--attention_heads', type=int, default=4,
                        help='Attention融合方式中多头注意力的头数')
    parser.add_argument('--attention_dropout', type=float, default=0.1,
                        help='Attention的dropout率')
    parser.add_argument('--encode_feature', type=str, default="feature",
                        choices=["feature", "embedding"],
                        help='SingleEncoder_Fusion_LSTM模型：feature表示原始特征经过TransformerEncoderLayer，embedding表示embedding特征经过TransformerEncoderLayer')

    # 分类阈值参数
    parser.add_argument('--train_threshold', type=float, default=0.5,
                        help='训练时用于计算准确率的分类阈值（适用于不平衡数据集）')

    # 训练参数
    parser.add_argument('--batch_size', type=int, default=1024,
                        help='批次大小')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='学习率')
    parser.add_argument('--epochs', type=int, default=50,
                        help='训练轮数')
    parser.add_argument('--patience', type=int, default=50,
                        help='早停机制的耐心值')
    parser.add_argument('--num_models', type=int, default=3,
                        help='训练的模型数量')

    # 模型结构参数
    parser.add_argument('--hidden_size', type=int, default=100,
                        help='隐藏层大小')
    parser.add_argument('--num_layers', type=int, default=2,
                        help='LSTM层数')
    parser.add_argument('--sequence_length', type=int, default=12,
                        help='序列长度')
    parser.add_argument('--input_size', type=int, default=25,
                        help='输入特征数量')
    parser.add_argument('--output_size', type=int, default=2,
                        help='输出类别数量')

    # 损失函数参数
    parser.add_argument('--loss_threshold', type=float, default=0.9,
                        help='损失函数阈值')
    parser.add_argument('--lambda_param', type=float, default=2.0,
                        help='Lambda参数')
    parser.add_argument('--gamma_param', type=float, default=2.0,
                        help='Gamma参数')

    # 损失函数选择与随机种子
    parser.add_argument('--loss_type', type=str, default='threshold',
                        choices=['threshold', 'ce'],
                        help='选择损失函数: threshold 为 ThresholdSensitiveLoss, ce 为带权重的CrossEntropyLoss')
    parser.add_argument('--seed', type=int, default=1,
                        help='随机种子，便于不同损失函数实验对比')

    # 测试和保存参数
    parser.add_argument('--ensemble_threshold', type=float, default=0.6,
                        help='集成测试阈值')
    parser.add_argument('--save_threshold', type=float, default=0.3,
                        help='保存结果阈值')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='权重衰减')
    parser.add_argument('--ensemble_method', type=str, default='dynamic',
                        choices=['dynamic', 'vote', 'weighted'],
                        help='模型聚合方式: dynamic 为当前的动态加权, vote 为投票法, weighted 为基于验证集BACC的静态加权')

    # Informer模型参数
    parser.add_argument('--d_model', type=int, default=256,
                        help='Informer模型的维度')
    parser.add_argument('--n_heads', type=int, default=8,
                        help='Informer模型的多头注意力头数')
    parser.add_argument('--e_layers', type=int, default=2,
                        help='Informer编码器层数')
    parser.add_argument('--d_layers', type=int, default=1,
                        help='Informer解码器层数')
    parser.add_argument('--d_ff', type=int, default=512,
                        help='Informer前馈网络维度')
    parser.add_argument('--informer_dropout', type=float, default=0.1,
                        help='Informer模型的dropout率')
    parser.add_argument('--attn_type', type=str, default='prob',
                        choices=['prob', 'full'],
                        help='Informer注意力类型：prob或full')
    parser.add_argument('--activation', type=str, default='gelu',
                        choices=['relu', 'gelu'],
                        help='Informer激活函数类型')

    # === 新增：不平衡集成策略参数 ===
    parser.add_argument('--imbalance_start', type=float, default=0.5,
                        help='起始不平衡比例 (Positive/Negative)')
    parser.add_argument('--imbalance_end', type=float, default=2.0,
                        help='结束不平衡比例 (Positive/Negative)')
    parser.add_argument('--imbalance_step', type=float, default=0.25,
                        help='不平衡比例步长')
    parser.add_argument('--use_smote_enn', action='store_true', default=True,
                        help='是否使用 SMOTE-ENN 进行数据增强和清洗')


    # 其他参数
    # parser.add_argument('--device', type=str, default="auto",
    #                     choices=["auto", "cpu", "cuda"],
    #                     help='运行设备')
    parser.add_argument('--device', type=str, default="auto",
                        # choices=["auto", "cpu", "cuda"],  <-- 删除或注释掉这一行
                        help='运行设备，例如: auto, cuda:0, cuda:1, cpu')
    parser.add_argument('--verbose', action='store_true',
                        help='详细输出模式')
    parser.add_argument('--description', type=str, default="test",
                        help='实验描述')

    # CCL模型参数
    parser.add_argument('--ccl_feature_dim', type=int, default=256,
                        help='CCL模型特征维度')
    parser.add_argument('--ccl_num_heads', type=int, default=8,
                        help='CCL模型注意力头数')
    parser.add_argument('--ccl_num_transformer_layers', type=int, default=2,
                        help='CCL模型Transformer层数')
    parser.add_argument('--ccl_alpha', type=float, default=0.5,
                        help='CCL模型损失权重alpha（Lself + alpha * Lk，alpha控制Lk损失的权重）')

    # CCL_FUSION参数（用于LSTM和InformerLSTM模型）
    parser.add_argument('--ccl_fusion_alpha', type=float, default=0.5,
                        help='CCL_FUSION融合方法的损失权重alpha（当fusion_method=CCL_FUSION时使用）')
    
    # CCL_FUSION消融实验参数：控制各组件的启用/禁用
    # 使用 action='store_false' 配合 dest，这样默认是True，传递参数时设为False
    parser.add_argument('--no_use_ccl_component_P', action='store_false', dest='use_ccl_component_P',
                        help='禁用P组件（原始特征独特知识），用于消融实验')
    parser.add_argument('--no_use_ccl_component_G', action='store_false', dest='use_ccl_component_G',
                        help='禁用G组件（embedding特征独特知识），用于消融实验')
    parser.add_argument('--no_use_ccl_component_C', action='store_false', dest='use_ccl_component_C',
                        help='禁用C组件（公共知识），用于消融实验')
    parser.add_argument('--no_use_ccl_component_S', action='store_false', dest='use_ccl_component_S',
                        help='禁用S组件（协同知识），用于消融实验')
    
    # 设置默认值为True
    parser.set_defaults(use_ccl_component_P=True, use_ccl_component_G=True,
                        use_ccl_component_C=True, use_ccl_component_S=True)

    return parser.parse_args()


# 解析命令行参数
args = parse_args()

# --- 计算需要的模型数量和比例列表 ---
IMBALANCE_START = args.imbalance_start
IMBALANCE_END = args.imbalance_end
IMBALANCE_STEP = args.imbalance_step
USE_SMOTE_ENN = args.use_smote_enn

# 生成比例列表 (例如 [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0])
# 使用 numpy 生成并处理浮点数精度
target_ratios = np.arange(IMBALANCE_START, IMBALANCE_END + IMBALANCE_STEP/1000.0, IMBALANCE_STEP).tolist()
target_ratios = [round(r, 2) for r in target_ratios]

# 覆盖 NUM_MODELS
NUM_MODELS = len(target_ratios)
args.num_models = NUM_MODELS 

print(f"🔄 动态集成策略已启用:")
print(f"   📊 比例范围: {IMBALANCE_START} -> {IMBALANCE_END}, 步长: {IMBALANCE_STEP}")
print(f"   🔢 计算得出的模型数量: {NUM_MODELS}")
print(f"   🎯 目标比例列表 (Pos/Neg): {target_ratios}")


# 根据参数设置全局变量
DATA_FILE = args.data_file
DATA_FILE_WITH_EMBEDDING = args.data_file_with_embedding
USE_EMBEDDING_FUSION = args.use_embedding_fusion
USE_MODEL = args.use_model
FUSION_METHOD = args.fusion_method
ATTENTION_HEADS = args.attention_heads
ATTENTION_DROPOUT = args.attention_dropout
TRAIN_THRESHOLD = args.train_threshold
BATCH_SIZE = args.batch_size
LEARNING_RATE = args.learning_rate
EPOCHS = args.epochs
HIDDEN_SIZE = args.hidden_size
NUM_LAYERS = args.num_layers
SEQUENCE_LENGTH = args.sequence_length
INPUT_SIZE = args.input_size
OUTPUT_SIZE = args.output_size
PATIENCE = args.patience
NUM_MODELS = args.num_models
LOSS_THRESHOLD = args.loss_threshold
LAMBDA_PARAM = args.lambda_param
GAMMA_PARAM = args.gamma_param
LOSS_TYPE = args.loss_type
ENSEMBLE_THRESHOLD = args.ensemble_threshold
SAVE_THRESHOLD = args.save_threshold
WEIGHT_DECAY = args.weight_decay
VERBOSE = args.verbose
DES = args.description
D_MODEL = args.d_model
N_HEADS = args.n_heads
E_LAYERS = args.e_layers
D_LAYERS = args.d_layers
D_FF = args.d_ff
INFORMER_DROPOUT = args.informer_dropout
ATTN_TYPE = args.attn_type
ACTIVATION = args.activation
ENCODE_FEATURE = (args.encode_feature == "feature")  # True表示原始特征经过编码器，False表示embedding特征经过编码器
CCL_FEATURE_DIM = args.ccl_feature_dim
CCL_NUM_HEADS = args.ccl_num_heads
CCL_NUM_TRANSFORMER_LAYERS = args.ccl_num_transformer_layers
CCL_ALPHA = args.ccl_alpha
CCL_FUSION_ALPHA = args.ccl_fusion_alpha
ENSEMBLE_METHOD = args.ensemble_method
USE_CCL_COMPONENT_P = args.use_ccl_component_P
USE_CCL_COMPONENT_G = args.use_ccl_component_G
USE_CCL_COMPONENT_C = args.use_ccl_component_C
USE_CCL_COMPONENT_S = args.use_ccl_component_S

# 随机种子设置，便于不同损失函数实验之间对比
SEED = args.seed
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# 设置设备
if args.device == "auto":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
else:
    DEVICE = torch.device(args.device)

# 创建结果保存目录和文件
# 确定融合方式目录名称
if USE_EMBEDDING_FUSION:
    fusion_dir = FUSION_METHOD
else:
    fusion_dir = "no_embedding"
# 三级目录：基础目录 -> 模型名称 -> 融合方式
RESULTS_DIR = os.path.join("results_informerLSTM_MKD_nums", USE_MODEL, fusion_dir)
if not os.path.exists(RESULTS_DIR):
    os.makedirs(RESULTS_DIR)
    print(f"📁 创建结果目录: {RESULTS_DIR}")

# 结果数据保存目录：resultData/<model>/<fusion>/<timestamp>
RESULTS_DATA_ROOT = os.path.join("resultData", USE_MODEL, fusion_dir)
os.makedirs(RESULTS_DATA_ROOT, exist_ok=True)

# 生成结果文件名（包含时间戳）
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
result_filename = f"result_{timestamp}.txt"
result_filepath = os.path.join(RESULTS_DIR, result_filename)


# 创建结果记录器
class ResultLogger:
    def __init__(self, filepath):
        self.filepath = filepath
        self.session_start_time = datetime.now()

    def log(self, message, print_to_console=True):
        """记录消息到文件和控制台"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_message = f"[{timestamp}] {message}"

        # 追加到文件
        with open(self.filepath, 'a', encoding='utf-8') as f:
            f.write(log_message + "\n")

        # 打印到控制台
        if print_to_console:
            print(message)

    def log_separator(self, char="=", length=80):
        """记录分隔线"""
        separator = char * length
        self.log(separator, print_to_console=False)

    def log_session_info(self):
        """记录会话开始信息"""
        self.log_separator()
        self.log(f"🚀 深度学习模型训练系统启动")
        self.log(f"📅 会话开始时间: {self.session_start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        self.log(f"💻 运行设备: {DEVICE}")
        self.log(f"🐍 Python版本: {torch.__version__}")
        self.log(f"🔥 PyTorch版本: {torch.__version__}")
        self.log(f"📊 CUDA可用: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            self.log(f"🎮 GPU设备: {torch.cuda.get_device_name(0)}")
            self.log(f"💾 GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.1f} GB")
        self.log_separator()

    def log_config_params(self):
        """记录配置参数"""
        self.log("📋 模型配置参数:")
        self.log(f"   📁 数据文件: {DATA_FILE_WITH_EMBEDDING if USE_EMBEDDING_FUSION else DATA_FILE}")
        self.log(f"   🤖 使用模型: {USE_MODEL}")
        self.log(f"   🔗 使用Embedding融合: {USE_EMBEDDING_FUSION}")
        self.log(f"   🔄 融合方式: {FUSION_METHOD}")
        self.log(f"   🧮 集成方法: {ENSEMBLE_METHOD}")
        if USE_EMBEDDING_FUSION and (
                FUSION_METHOD == "attention" or FUSION_METHOD == "reverse_attention" or FUSION_METHOD == "co_attention" or FUSION_METHOD == "attention_add"):
            self.log(f"   🎯 Attention头数: {ATTENTION_HEADS}")
            self.log(f"   💧 Attention Dropout: {ATTENTION_DROPOUT}")
        self.log(f"   🎲 训练分类阈值: {TRAIN_THRESHOLD}")
        self.log(f"   📦 批次大小: {BATCH_SIZE}")
        self.log(f"   📈 学习率: {LEARNING_RATE}")
        self.log(f"   🔄 训练轮数: {EPOCHS}")
        self.log(f"   🧠 隐藏层大小: {HIDDEN_SIZE}")
        self.log(f"   📚 LSTM层数: {NUM_LAYERS}")
        self.log(f"   📏 序列长度: {SEQUENCE_LENGTH}")
        self.log(f"   📊 输入特征数: {INPUT_SIZE}")
        self.log(f"   🎯 输出类别数: {OUTPUT_SIZE}")
        self.log(f"   ⏰ 早停耐心值: {PATIENCE}")
        self.log(f"   🔢 训练模型数量: {NUM_MODELS}")
        self.log(f"   ⚖️  不平衡处理: SMOTE-ENN = {USE_SMOTE_ENN}")
        self.log(f"   🔢 动态模型数量: {NUM_MODELS} (Ratios: {target_ratios})")
        if FUSION_METHOD == "CCL_FUSION":
            enabled_components = []
            if USE_CCL_COMPONENT_P:
                enabled_components.append("P")
            if USE_CCL_COMPONENT_G:
                enabled_components.append("G")
            if USE_CCL_COMPONENT_C:
                enabled_components.append("C")
            if USE_CCL_COMPONENT_S:
                enabled_components.append("S")
            self.log(f"   🔬 CCL_FUSION消融实验: 启用组件 = {', '.join(enabled_components) if enabled_components else '无'}")
        if USE_MODEL == "Informer" or USE_MODEL == "InformerLSTM":
            self.log(f"   📐 Informer维度(d_model): {D_MODEL}")
            self.log(f"   🎯 Informer注意力头数(n_heads): {N_HEADS}")
            self.log(f"   📚 Informer编码器层数(e_layers): {E_LAYERS}")
            self.log(f"   📚 Informer解码器层数(d_layers): {D_LAYERS}")
            self.log(f"   🔄 Informer前馈网络维度(d_ff): {D_FF}")
            self.log(f"   💧 Informer Dropout: {INFORMER_DROPOUT}")
            self.log(f"   🎭 Informer注意力类型: {ATTN_TYPE}")
            self.log(f"   ⚡ Informer激活函数: {ACTIVATION}")
            if USE_MODEL == "InformerLSTM":
                self.log(f"   🧠 LSTM隐藏层大小: {HIDDEN_SIZE}")
                self.log(f"   📚 LSTM层数: {NUM_LAYERS}")
        self.log(f"   📝 实验描述: {DES}")
        self.log_separator()

    def log_training_result(self, model_idx, epoch, epoch_loss, train_accuracy, class_accuracy, epoch_time):
        """记录训练结果"""
        progress = (epoch + 1) / EPOCHS * 100
        self.log(f'📈 Model {model_idx} Epoch [{epoch + 1:2d}/{EPOCHS}] ({progress:5.1f}%) | '
                 f'⏱️  {epoch_time:.1f}s | '
                 f'📉 Loss: {epoch_loss:.4f} | '
                 f'🎯 Acc: {train_accuracy:.4f} | '
                 f'📊 Class0: {class_accuracy[0]:.3f} | '
                 f'📊 Class1: {class_accuracy[1]:.3f}')

    def log_model_metrics(self, model_idx, sensitivity, specificity, bacc):
        """记录模型性能指标"""
        self.log(f"   Model {model_idx}: Sensitivity={sensitivity:.4f}, Specificity={specificity:.4f}, BACC={bacc:.4f}")

    def log_test_result(self, test_accuracy, class_accuracy, auc_score, bacc, test_time):
        """记录测试结果"""
        self.log(f"   ⏱️  测试耗时: {test_time:.1f}s")
        self.log(f"   🎯 集成测试准确率: {test_accuracy:.4f}")
        self.log(f"   📈 Class 0 准确率: {class_accuracy[0]:.4f}")
        self.log(f"   📈 Class 1 准确率: {class_accuracy[1]:.4f}")
        self.log(f"   📊 AUC: {auc_score:.4f}")
        self.log(f"   ⚖️  BACC (平衡准确率): {bacc:.4f}")

    def log_final_summary(self, total_time):
        """记录最终总结"""
        self.log_separator()
        self.log("🎉 程序执行完成！")
        self.log(f"📅 结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        self.log(f"⏱️  总耗时: {total_time:.1f}s")
        self.log_separator()


# 初始化结果记录器
logger = ResultLogger(result_filepath)

# 记录会话信息和配置参数
logger.log_session_info()
logger.log_config_params()


class RiverDataset(Dataset):
    def __init__(self, sequences, labels, targets, embedding_sequences=None, gauge_ids=None):
        self.sequences = sequences
        self.labels = labels
        self.targets = targets
        self.embedding_sequences = embedding_sequences
        self.gauge_ids = gauge_ids

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        if self.embedding_sequences is not None:
            return (
                torch.tensor(self.sequences[idx], dtype=torch.float32),
                torch.tensor(self.labels[idx], dtype=torch.long),
                torch.tensor(self.targets[idx], dtype=torch.float32),  # 返回target值
                torch.tensor(self.embedding_sequences[idx], dtype=torch.float32)  # 返回embedding序列
            )
        else:
            return (
                torch.tensor(self.sequences[idx], dtype=torch.float32),
                torch.tensor(self.labels[idx], dtype=torch.long),
                torch.tensor(self.targets[idx], dtype=torch.float32)  # 返回target值
            )


from sklearn.preprocessing import MinMaxScaler


def preprocess_data(file_path, SEQUENCE_LENGTH=SEQUENCE_LENGTH, use_embedding_fusion=False):
    data = pd.read_csv(file_path, low_memory=False)
    print(f"原始数据形状: {data.shape}")
    data["gaugeid"] = data["gaugeid"].astype(str).astype("category").cat.codes
    if 'dates' in data.columns:
        data.drop(columns=['dates'], inplace=True)

    data["level"] = 0
    data.loc[data["target"] > 0, "level"] = 1

    print(f"处理后数据形状: {data.shape}")

    # 分离embedding特征和其他特征
    if use_embedding_fusion:
        # 获取embedding特征列名 (A00-A63)
        embedding_columns = [f'A{i:02d}' for i in range(64)]
        # 检查embedding列是否存在
        available_embedding_columns = [col for col in embedding_columns if col in data.columns]
        print(f"找到的embedding列: {len(available_embedding_columns)}")

        # 获取非embedding特征
        non_embedding_columns = [col for col in data.columns if
                                 col not in embedding_columns and col not in ['gaugeid', 'level', 'target']]
        print(f"非embedding特征数量: {len(non_embedding_columns)}")

        # 初始化 MinMaxScaler
        scaler = MinMaxScaler(feature_range=(0, 1))

        # 只对非embedding特征进行归一化
        if non_embedding_columns:
            scaled_features = scaler.fit_transform(data[non_embedding_columns])
            data[non_embedding_columns] = scaled_features

        # embedding特征不进行归一化处理
        features_to_scale = non_embedding_columns
        # 确保特征顺序：先非embedding特征，后embedding特征
        all_features = non_embedding_columns + available_embedding_columns
        print(f"总特征数量: {len(all_features)}")
        print(f"非embedding特征数量: {len(non_embedding_columns)}")
        print(f"embedding特征数量: {len(available_embedding_columns)}")
    else:
        # 原始方式：所有特征一起处理
        # 初始化 MinMaxScaler
        scaler = MinMaxScaler(feature_range=(0, 1))

        # 选择需要归一化的特征列
        features_to_scale = data.columns.drop(['gaugeid', 'level', 'target'])

        # 归一化特征
        scaled_features = scaler.fit_transform(data[features_to_scale])

        # 将归一化后的特征替换回数据框
        data[features_to_scale] = scaled_features
        all_features = features_to_scale

    sequences, labels, targets, embedding_sequences = [], [], [], []
    gauge_ids = []
    
    # 统计站点信息
    total_gauge_ids = data["gaugeid"].unique()
    total_sites = len(total_gauge_ids)
    discarded_sites = 0
    used_sites = set()

    for gauge_id, group in data.groupby("gaugeid", group_keys=False):  # gauge_id对应的是组号 group表示的是这里面的子集
        if len(group) >= SEQUENCE_LENGTH:
            used_sites.add(gauge_id)
            for i in range(len(group) - SEQUENCE_LENGTH):
                # 构建序列特征
                sequence = group.iloc[i:i + SEQUENCE_LENGTH][all_features].values
                sequences.append(sequence)

                # 构建embedding序列（如果使用embedding融合）
                if use_embedding_fusion and available_embedding_columns:
                    embedding_sequence = group.iloc[i:i + SEQUENCE_LENGTH][available_embedding_columns].values
                    embedding_sequences.append(embedding_sequence)

                label = group["level"].iloc[i + SEQUENCE_LENGTH]
                labels.append(label)
                targets.append(group["target"].iloc[i + SEQUENCE_LENGTH])
                gauge_ids.append(gauge_id)
        else:
            discarded_sites += 1

    sequences = np.array(sequences)
    labels = np.array(labels)
    targets = np.array(targets)

    if use_embedding_fusion and embedding_sequences:
        embedding_sequences = np.array(embedding_sequences)
        print(f"生成的embedding序列数量: {len(embedding_sequences)}")
        print(f"embedding序列形状: {embedding_sequences.shape}")
    else:
        embedding_sequences = None

    print(f"生成的序列数量: {len(sequences)}")
    print(f"生成的标签数量: {len(labels)}")
    print(f"生成的目标值数量: {len(targets)}")
    print(f"📊 站点统计信息:")
    print(f"   总站点数: {total_sites}")
    print(f"   使用的站点数: {len(used_sites)}")
    print(f"   因数据长度不足而舍弃的站点数: {discarded_sites} (序列长度要求: {SEQUENCE_LENGTH})")
    
    # 将统计信息存储为全局变量，以便后续记录到日志
    global site_statistics
    site_statistics = {
        'total_sites': total_sites,
        'used_sites': len(used_sites),
        'discarded_sites': discarded_sites,
        'sequence_length': SEQUENCE_LENGTH
    }

    if len(sequences) == 0 or len(labels) == 0 or len(targets) == 0:
        raise ValueError("未能生成任何序列、标签或目标值，请检查数据和配置参数。")

    # 保存 scaler 以便以后使用
    return sequences, labels, targets, embedding_sequences, np.array(gauge_ids)


# 根据是否使用embedding融合选择数据文件
logger.log("📂 数据加载阶段:")
if USE_EMBEDDING_FUSION:
    file_path = DATA_FILE_WITH_EMBEDDING
    logger.log(f"   🔗 使用embedding融合，数据文件: {file_path}")
else:
    file_path = DATA_FILE
    logger.log(f"   📊 不使用embedding融合，数据文件: {file_path}")

logger.log("   ⏳ 正在加载和预处理数据...")
start_time = time.time()

try:
    sequences, labels, targets, embedding_sequences, gauge_ids = preprocess_data(
        file_path, use_embedding_fusion=USE_EMBEDDING_FUSION)
    load_time = time.time() - start_time
    logger.log(f"   ✅ 数据加载完成，耗时: {load_time:.2f}秒")
except ValueError as e:
    logger.log(f"   ❌ 数据加载失败: {e}")
    exit(1)

# 记录数据统计信息
logger.log("📊 数据统计信息:")
logger.log(f"   📈 总序列数: {len(sequences)}")
logger.log(f"   🏷️  标签分布: Class 0: {np.sum(labels == 0)}, Class 1: {np.sum(labels == 1)}")
logger.log(f"   📏 序列形状: {sequences.shape}")
if embedding_sequences is not None:
    logger.log(f"   🔗 Embedding序列形状: {embedding_sequences.shape}")
logger.log(f"   🎯 目标值范围: [{np.min(targets):.4f}, {np.max(targets):.4f}]")

# 记录站点统计信息
if 'site_statistics' in globals():
    logger.log("📊 站点统计信息（数据预处理阶段）:")
    logger.log(f"   📍 总站点数: {site_statistics['total_sites']}")
    logger.log(f"   📍 使用的站点数: {site_statistics['used_sites']}")
    logger.log(f"   📍 因数据长度不足而舍弃的站点数: {site_statistics['discarded_sites']} (序列长度要求: {site_statistics['sequence_length']})")

# 创建数据集
logger.log("📦 创建数据集...")
dataset = RiverDataset(sequences, labels, targets, embedding_sequences, gauge_ids)
# 划分：60% 训练集，20% 验证集，20% 测试集
train_size = int(0.6 * len(dataset))
val_size = int(0.2 * len(dataset))
test_size = len(dataset) - train_size - val_size
train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])

logger.log(f"   📚 训练集大小: {train_size}")
logger.log(f"   ✅ 验证集大小: {val_size}")
logger.log(f"   🧪 测试集大小: {test_size}")

# 统计各数据集中的站点数量
train_gauge_ids = set(gauge_ids[train_dataset.indices])
val_gauge_ids = set(gauge_ids[val_dataset.indices])
test_gauge_ids = set(gauge_ids[test_dataset.indices])

logger.log(f"   📍 训练集中的站点数: {len(train_gauge_ids)}")
logger.log(f"   📍 验证集中的站点数: {len(val_gauge_ids)}")
logger.log(f"   📍 测试集中的站点数: {len(test_gauge_ids)}")
logger.log(f"   📍 训练集中唯一站点: {sorted(list(train_gauge_ids))[:10]}{'...' if len(train_gauge_ids) > 10 else ''}")
logger.log(f"   📍 验证集中唯一站点: {sorted(list(val_gauge_ids))[:10]}{'...' if len(val_gauge_ids) > 10 else ''}")
logger.log(f"   📍 测试集中唯一站点: {sorted(list(test_gauge_ids))[:10]}{'...' if len(test_gauge_ids) > 10 else ''}")

# 创建数据加载器

val_dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_dataloader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

def process_imbalanced_data(dataset_subset, ratios, use_smote_enn=True):
    """
    1. 提取训练子集数据
    2. 展平数据用于 SMOTE-ENN
    3. 执行 SMOTE-ENN 清洗
    4. 根据 ratios 生成多个不同的子数据集 DataLoader
    """
    print("🔄 开始处理不平衡数据 (SMOTE-ENN + 动态采样)...")
    
    # 1. 从 Subset 中提取实际数据
    indices = dataset_subset.indices
    
    # 获取原始数据 (基于 full_dataset 的引用)
    # dataset_subset.dataset 指向 full_dataset
    origin = dataset_subset.dataset
    
    X_seq = origin.sequences[indices]  # [N, T, D]
    Y = origin.labels[indices]         # [N]
    
    if origin.embedding_sequences is not None:
        X_emb = origin.embedding_sequences[indices] # [N, T, EmbD]
        # 拼接特征用于 SMOTE: [N, T, D+EmbD]
        X_combined = np.concatenate([X_seq, X_emb], axis=2)
    else:
        X_combined = X_seq
        
    # 2. 展平: [N, T, Features] -> [N, T * Features]
    N, T, F_dim = X_combined.shape
    X_flat = X_combined.reshape(N, -1)
    
    # 3. SMOTE-ENN (过采样 + 清洗)
    if use_smote_enn:
        print(f"   🛠️  应用 SMOTE-ENN... (原始形状: {X_flat.shape}, 类别分布: {np.bincount(Y)})")
        # smote_enn = SMOTEENN(random_state=SEED) 
        # 为了更可控，分别定义
        smote = SMOTE(sampling_strategy='auto', random_state=SEED)
        enn = EditedNearestNeighbours(sampling_strategy='all') # 清洗所有类别
        smote_enn = SMOTEENN(smote=smote, enn=enn, random_state=SEED)
        
        X_resampled_flat, Y_resampled = smote_enn.fit_resample(X_flat, Y)
        print(f"   ✅ SMOTE-ENN 完成. (新形状: {X_resampled_flat.shape}, 类别分布: {np.bincount(Y_resampled)})")
    else:
        X_resampled_flat, Y_resampled = X_flat, Y
        
    # 4. 根据目标比例生成子数据集
    sub_dataloaders = []
    
    # 分离正负样本索引
    idx_0 = np.where(Y_resampled == 0)[0]
    idx_1 = np.where(Y_resampled == 1)[0]
    
    # X_resampled_flat 需要还原回 3D
    # 注意：Targets (Regression值) 在 SMOTE 后丢失。
    # 对于合成样本，我们将 target 设为 label 的值 (0.0 或 1.0)，这对于二分类任务是安全的兜底策略
    
    for ratio in ratios:
        # Ratio = Pos / Neg  =>  Neg = Pos / Ratio
        # 策略：保留所有正样本 (Class 1)，下采样负样本 (Class 0) 以匹配 Ratio
        # 如果负样本不足，则取全部负样本 (此时 Ratio 可能达不到，但在 SMOTE 后通常正负都很多)
        
        n_pos = len(idx_1)
        n_neg_needed = int(n_pos / ratio)
        
        # 确保不越界
        if n_neg_needed > len(idx_0):
            print(f"   ⚠️  Ratio {ratio}: 需要负样本 {n_neg_needed}, 但只有 {len(idx_0)}. 使用全部负样本。")
            current_idx_0 = idx_0
        else:
            # 随机采样负样本
            current_idx_0 = np.random.choice(idx_0, n_neg_needed, replace=False)
            
        # 合并索引
        subset_indices = np.concatenate([idx_1, current_idx_0])
        np.random.shuffle(subset_indices)
        
        # 提取数据并重塑回 3D
        X_subset_flat = X_resampled_flat[subset_indices]
        Y_subset = Y_resampled[subset_indices]
        
        # Reshape back: [N_subset, T, F_dim]
        X_subset_3d = X_subset_flat.reshape(len(subset_indices), T, F_dim)
        
        # 分离 seq 和 embedding
        if origin.embedding_sequences is not None:
            # 原始 X_seq 维度
            seq_dim = origin.sequences.shape[2]
            X_seq_subset = X_subset_3d[:, :, :seq_dim]
            X_emb_subset = X_subset_3d[:, :, seq_dim:]
        else:
            X_seq_subset = X_subset_3d
            X_emb_subset = None
            
        # 生成 Targets (对于合成数据，使用 Label 作为 Target)
        # 这是一个简化处理，因为 SMOTE 无法生成对应的回归 target
        Targets_subset = Y_subset.astype(float)
        
        # 创建 Dataset 和 DataLoader
        sub_dataset = RiverDataset(X_seq_subset, Y_subset, Targets_subset, X_emb_subset, gauge_ids=None)
        sub_loader = DataLoader(sub_dataset, batch_size=BATCH_SIZE, shuffle=True)
        
        print(f"   📦 生成子数据集 (Ratio={ratio}): 样本数 {len(sub_dataset)} (Pos:{len(idx_1)}, Neg:{len(current_idx_0)})")
        sub_dataloaders.append(sub_loader)
        
    return sub_dataloaders

train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
train_dataloaders = process_imbalanced_data(train_dataset, target_ratios, use_smote_enn=USE_SMOTE_ENN)

# 修正日志记录：现在是多个DataLoader，不能直接打印 len(train_dataloader)
logger.log(f"   📦 生成了 {len(train_dataloaders)} 个子训练集 (对应不同不平衡比例)")
for idx, loader in enumerate(train_dataloaders):
    logger.log(f"      - Sub-dataset {idx+1} 批次数: {len(loader)}")

logger.log(f"   📦 验证批次数: {len(val_dataloader)}")
logger.log(f"   📦 测试批次数: {len(test_dataloader)}")
logger.log_separator()


# *******************Informer模块********************

# ====================== Informer模型组件 ======================
class TriangularCausalMask():
    def __init__(self, B, L, device="cpu"):
        mask_shape = [B, 1, L, L]
        with torch.no_grad():
            self._mask = torch.triu(torch.ones(mask_shape, dtype=torch.bool), diagonal=1).to(device)

    @property
    def mask(self):
        return self._mask


class ProbMask():
    def __init__(self, B, H, L, index, scores, device="cpu"):
        # 添加边界检查
        if L <= 0 or scores.shape[-1] <= 0:
            self._mask = torch.zeros(scores.shape, dtype=torch.bool, device=device)
            return

        # 确保索引在有效范围内
        index = torch.clamp(index, 0, L - 1)

        _mask = torch.ones(L, scores.shape[-1], dtype=torch.bool).to(device).triu(1)
        _mask_ex = _mask[None, None, :].expand(B, H, L, scores.shape[-1])
        indicator = _mask_ex[torch.arange(B, device=device)[:, None, None],
                    torch.arange(H, device=device)[None, :, None],
                    index, :].to(device)
        self._mask = indicator.view(scores.shape).to(device)

    @property
    def mask(self):
        return self._mask


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEmbedding, self).__init__()
        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.pe[:, :x.size(1)]


class TokenEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super(TokenEmbedding, self).__init__()
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        self.tokenConv = nn.Conv1d(in_channels=c_in, out_channels=d_model,
                                   kernel_size=3, padding=padding, padding_mode='circular')
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')

    def forward(self, x):
        x = self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)
        return x


class FixedEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super(FixedEmbedding, self).__init__()

        w = torch.zeros(c_in, d_model).float()
        w.require_grad = False

        position = torch.arange(0, c_in).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)).exp()

        w[:, 0::2] = torch.sin(position * div_term)
        w[:, 1::2] = torch.cos(position * div_term)

        self.emb = nn.Embedding(c_in, d_model)
        self.emb.weight = nn.Parameter(w, requires_grad=False)

    def forward(self, x):
        return self.emb(x).detach()


class TemporalEmbedding(nn.Module):
    def __init__(self, d_model, embed_type='fixed', freq='h'):
        super(TemporalEmbedding, self).__init__()

        minute_size = 4;
        hour_size = 24
        weekday_size = 7;
        day_size = 32;
        month_size = 13

        Embed = FixedEmbedding if embed_type == 'fixed' else nn.Embedding
        if freq == 't':
            self.minute_embed = Embed(minute_size, d_model)
        self.hour_embed = Embed(hour_size, d_model)
        self.weekday_embed = Embed(weekday_size, d_model)
        self.day_embed = Embed(day_size, d_model)
        self.month_embed = Embed(month_size, d_model)

    def forward(self, x):
        x = x.long()

        minute_x = self.minute_embed(x[:, :, 4]) if hasattr(self, 'minute_embed') else 0.
        hour_x = self.hour_embed(x[:, :, 3])
        weekday_x = self.weekday_embed(x[:, :, 2])
        day_x = self.day_embed(x[:, :, 1])
        month_x = self.month_embed(x[:, :, 0])

        return hour_x + weekday_x + day_x + month_x + minute_x


class TimeFeatureEmbedding(nn.Module):
    def __init__(self, d_model, embed_type='timeF', freq='h'):
        super(TimeFeatureEmbedding, self).__init__()

        freq_map = {'h': 4, 't': 5, 's': 6, 'm': 1, 'a': 1, 'w': 2, 'd': 3, 'b': 3}
        d_inp = freq_map[freq]
        self.embed = nn.Linear(d_inp, d_model)

    def forward(self, x):
        return self.embed(x)


class DataEmbedding(nn.Module):
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding, self).__init__()

        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.temporal_embedding = TemporalEmbedding(d_model=d_model, embed_type=embed_type,
                                                    freq=freq) if embed_type != 'timeF' else TimeFeatureEmbedding(
            d_model=d_model, embed_type=embed_type, freq=freq)

        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark):
        x = self.value_embedding(x) + self.position_embedding(x) + self.temporal_embedding(x_mark)

        return self.dropout(x)


class FullAttention(nn.Module):
    def __init__(self, mask_flag=True, factor=5, scale=None, attention_dropout=0.1, output_attention=False):
        super(FullAttention, self).__init__()
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, queries, keys, values, attn_mask):
        B, L, H, E = queries.shape
        _, S, _, D = values.shape
        scale = self.scale or 1. / sqrt(E)

        scores = torch.einsum("blhe,bshe->bhls", queries, keys)
        if self.mask_flag:
            if attn_mask is None:
                attn_mask = TriangularCausalMask(B, L, device=queries.device)

            scores.masked_fill_(attn_mask.mask, -np.inf)

        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        V = torch.einsum("bhls,bshd->blhd", A, values)

        if self.output_attention:
            return (V.contiguous(), A)
        else:
            return (V.contiguous(), None)


class ProbAttention(nn.Module):
    def __init__(self, mask_flag=True, factor=5, scale=None, attention_dropout=0.1, output_attention=False):
        super(ProbAttention, self).__init__()
        self.factor = factor
        self.scale = scale
        self.mask_flag = mask_flag
        self.output_attention = output_attention
        self.dropout = nn.Dropout(attention_dropout)

    def _prob_QK(self, Q, K, sample_k, n_top):  # n_top: c*ln(L_q)
        # Q [B, H, L, D]
        B, H, L_K, E = K.shape
        _, _, L_Q, _ = Q.shape

        # 添加边界检查，确保维度有效
        if L_K <= 0 or L_Q <= 0:
            raise ValueError(f"Invalid dimensions: L_K={L_K}, L_Q={L_Q}")

        # 确保sample_k和n_top在有效范围内
        sample_k = max(1, min(sample_k, L_K))
        n_top = max(1, min(n_top, L_Q))

        # calculate the sampled Q_K
        K_expand = K.unsqueeze(-3).expand(B, H, L_Q, L_K, E)
        index_sample = torch.randint(L_K, (L_Q, sample_k), device=Q.device)  # real U = U_part(factor*ln(L_k))*L_q
        K_sample = K_expand[:, :, torch.arange(L_Q, device=Q.device).unsqueeze(1), index_sample, :]
        Q_K_sample = torch.matmul(Q.unsqueeze(-2), K_sample.transpose(-2, -1)).squeeze(-2)

        # find the Top_k query with sparisty measurement
        M = Q_K_sample.max(-1)[0] - torch.div(Q_K_sample.sum(-1), L_K)
        M_top = M.topk(n_top, sorted=False)[1]

        # 确保M_top索引在有效范围内
        M_top = torch.clamp(M_top, 0, L_Q - 1)

        # use the reduced Q to calculate Q_K
        Q_reduce = Q[torch.arange(B, device=Q.device)[:, None, None],
                   torch.arange(H, device=Q.device)[None, :, None],
                   M_top, :]  # factor*ln(L_q)
        Q_K = torch.matmul(Q_reduce, K.transpose(-2, -1))  # factor*ln(L_q)*L_k

        return Q_K, M_top

    def _get_initial_context(self, V, L_Q):
        B, H, L_V, D = V.shape
        if not self.mask_flag:
            # V_sum = V.sum(dim=-2)
            V_sum = V.mean(dim=-2)
            contex = V_sum.unsqueeze(-2).expand(B, H, L_Q, V_sum.shape[-1]).clone()
        else:  # use mask
            assert (L_Q == L_V)  # requires that L_Q == L_V, i.e. for self-attention only
            contex = V.cumsum(dim=-2)
        return contex

    def _update_context(self, context_in, V, scores, index, L_Q, attn_mask):
        B, H, L_V, D = V.shape

        # 确保索引在有效范围内
        if context_in.shape[2] != L_Q:
            raise ValueError(f"Context dimension mismatch: context_in.shape[2]={context_in.shape[2]}, L_Q={L_Q}")

        # 限制index范围，避免越界
        max_index = context_in.shape[2] - 1
        if max_index >= 0:
            index = torch.clamp(index, 0, max_index)

        if self.mask_flag:
            attn_mask = ProbMask(B, H, L_Q, index, scores, device=V.device)
            scores.masked_fill_(attn_mask.mask, -np.inf)

        attn = torch.softmax(scores, dim=-1)  # nn.Softmax(dim=-1)(scores)

        context_in[torch.arange(B, device=V.device)[:, None, None],
        torch.arange(H, device=V.device)[None, :, None],
        index, :] = torch.matmul(attn, V).type_as(context_in)
        if self.output_attention:
            attns = (torch.ones([B, H, L_V, L_V]) / L_V).type_as(attn).to(attn.device)
            attns[torch.arange(B, device=V.device)[:, None, None], torch.arange(H, device=V.device)[None, :, None],
            index, :] = attn
            return (context_in, attns)
        else:
            return (context_in, None)

    def forward(self, queries, keys, values, attn_mask):
        B, L_Q, H, D = queries.shape
        _, L_K, _, _ = keys.shape

        # 添加边界检查
        if L_K <= 0 or L_Q <= 0:
            raise ValueError(f"Invalid sequence lengths: L_K={L_K}, L_Q={L_Q}")

        queries = queries.transpose(2, 1)
        keys = keys.transpose(2, 1)
        values = values.transpose(2, 1)

        # 确保L_K和L_Q至少为1，避免log(0)或log(负数)
        L_K_safe = max(1, L_K)
        L_Q_safe = max(1, L_Q)

        U_part = self.factor * np.ceil(np.log(L_K_safe)).astype('int').item()  # c*ln(L_k)
        u = self.factor * np.ceil(np.log(L_Q_safe)).astype('int').item()  # c*ln(L_q)

        # 确保U_part和u至少为1且不超过序列长度
        U_part = max(1, min(U_part, L_K))
        u = max(1, min(u, L_Q))

        scores_top, index = self._prob_QK(queries, keys, sample_k=U_part, n_top=u)

        # add scale factor
        scale = self.scale or 1. / sqrt(D)
        if scale is not None:
            scores_top = scores_top * scale
        # get the context
        context = self._get_initial_context(values, L_Q)
        # update the context with selected top_k queries
        context, attn = self._update_context(context, values, scores_top, index, L_Q, attn_mask)

        return context.transpose(2, 1).contiguous(), attn


class AttentionLayer(nn.Module):
    def __init__(self, attention, d_model, n_heads,
                 d_keys=None, d_values=None, mix=False):
        super(AttentionLayer, self).__init__()

        d_keys = d_keys or (d_model // n_heads)
        d_values = d_values or (d_model // n_heads)

        self.inner_attention = attention
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_values * n_heads)
        self.out_projection = nn.Linear(d_values * n_heads, d_model)
        self.n_heads = n_heads
        self.mix = mix

    def forward(self, queries, keys, values, attn_mask):
        B, L, _ = queries.shape
        _, S, _ = keys.shape
        H = self.n_heads

        queries = self.query_projection(queries).view(B, L, H, -1)
        keys = self.key_projection(keys).view(B, S, H, -1)
        values = self.value_projection(values).view(B, S, H, -1)

        out, attn = self.inner_attention(
            queries,
            keys,
            values,
            attn_mask
        )
        if self.mix:
            out = out.transpose(2, 1).contiguous()
        out = out.view(B, L, -1)

        return self.out_projection(out), attn


class ConvLayer(nn.Module):
    def __init__(self, c_in):
        super(ConvLayer, self).__init__()
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        self.downConv = nn.Conv1d(in_channels=c_in,
                                  out_channels=c_in,
                                  kernel_size=3,
                                  padding=padding,
                                  padding_mode='circular')
        self.norm = nn.BatchNorm1d(c_in)
        self.activation = nn.ELU()
        self.maxPool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        x = self.downConv(x.permute(0, 2, 1))
        x = self.norm(x)
        x = self.activation(x)
        x = self.maxPool(x)
        x = x.transpose(1, 2)
        return x


class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, dropout=0.1, activation="relu"):
        super(EncoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, attn_mask=None):
        # x [B, L, D]
        # x = x + self.dropout(self.attention(
        #     x, x, x,
        #     attn_mask = attn_mask
        # ))
        new_x, attn = self.attention(
            x, x, x,
            attn_mask=attn_mask
        )
        x = x + self.dropout(new_x)

        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm2(x + y), attn


class Encoder(nn.Module):
    def __init__(self, attn_layers, conv_layers=None, norm_layer=None):
        super(Encoder, self).__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.conv_layers = nn.ModuleList(conv_layers) if conv_layers is not None else None
        self.norm = norm_layer

    def forward(self, x, attn_mask=None):
        # x [B, L, D]
        attns = []
        if self.conv_layers is not None:
            for attn_layer, conv_layer in zip(self.attn_layers, self.conv_layers):
                x, attn = attn_layer(x, attn_mask=attn_mask)
                x = conv_layer(x)
                attns.append(attn)
            x, attn = self.attn_layers[-1](x, attn_mask=attn_mask)
            attns.append(attn)
        else:
            for attn_layer in self.attn_layers:
                x, attn = attn_layer(x, attn_mask=attn_mask)
                attns.append(attn)

        if self.norm is not None:
            x = self.norm(x)

        return x, attns


class DecoderLayer(nn.Module):
    def __init__(self, self_attention, cross_attention, d_model, d_ff=None,
                 dropout=0.1, activation="relu"):
        super(DecoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.self_attention = self_attention
        self.cross_attention = cross_attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, cross, x_mask=None, cross_mask=None):
        x = x + self.dropout(self.self_attention(
            x, x, x,
            attn_mask=x_mask
        )[0])
        x = self.norm1(x)

        x = x + self.dropout(self.cross_attention(
            x, cross, cross,
            attn_mask=cross_mask
        )[0])

        y = x = self.norm2(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm3(x + y)


class Decoder(nn.Module):
    def __init__(self, layers, norm_layer=None):
        super(Decoder, self).__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm_layer

    def forward(self, x, cross, x_mask=None, cross_mask=None):
        for layer in self.layers:
            x = layer(x, cross, x_mask=x_mask, cross_mask=cross_mask)

        if self.norm is not None:
            x = self.norm(x)

        return x


class Informer(nn.Module):
    def __init__(self, enc_in, dec_in, c_out, seq_len, label_len, out_len,
                 factor=5, d_model=512, n_heads=8, e_layers=3, d_layers=2, d_ff=512,
                 dropout=0.0, attn='prob', embed='fixed', freq='h', activation='gelu',
                 output_attention=False, distil=True, mix=True,
                 device=torch.device('cuda:0')):
        super(Informer, self).__init__()
        self.pred_len = out_len
        self.attn = attn
        self.output_attention = output_attention

        # Encoding
        self.enc_embedding = DataEmbedding(enc_in, d_model, embed, freq, dropout)
        self.dec_embedding = DataEmbedding(dec_in, d_model, embed, freq, dropout)
        # Attention
        Attn = ProbAttention if attn == 'prob' else FullAttention
        # Encoder
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(Attn(False, factor, attention_dropout=dropout, output_attention=output_attention),
                                   d_model, n_heads, mix=False),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation
                ) for l in range(e_layers)
            ],
            [
                ConvLayer(
                    d_model
                ) for l in range(e_layers - 1)
            ] if distil else None,
            norm_layer=torch.nn.LayerNorm(d_model)
        )
        # Decoder
        self.decoder = Decoder(
            [
                DecoderLayer(
                    AttentionLayer(Attn(True, factor, attention_dropout=dropout, output_attention=False),
                                   d_model, n_heads, mix=mix),
                    AttentionLayer(FullAttention(False, factor, attention_dropout=dropout, output_attention=False),
                                   d_model, n_heads, mix=False),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation,
                )
                for l in range(d_layers)
            ],
            norm_layer=torch.nn.LayerNorm(d_model)
        )
        self.projection = nn.Linear(d_model, c_out, bias=True)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec,
                enc_self_mask=None, dec_self_mask=None, dec_enc_mask=None):
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out, attns = self.encoder(enc_out, attn_mask=enc_self_mask)

        dec_out = self.dec_embedding(x_dec, x_mark_dec)
        dec_out = self.decoder(dec_out, enc_out, x_mask=dec_self_mask, cross_mask=dec_enc_mask)
        dec_out = self.projection(dec_out)

        if self.output_attention:
            return dec_out[:, -self.pred_len:, :], attns
        else:
            return dec_out[:, -self.pred_len:, :]


class TransformerLSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, nhead, dim_feedforward,
                 use_embedding_fusion=False, embedding_dim=64, fusion_method="attention",
                 attention_heads=4, attention_dropout=0.1):
        super(TransformerLSTMModel, self).__init__()

        self.use_embedding_fusion = use_embedding_fusion
        self.embedding_dim = embedding_dim

        # 分离embedding特征和其他特征
        if use_embedding_fusion:
            # 计算非embedding特征的维度
            self.non_embedding_size = input_size - 64  # 减去64个embedding特征
            self.embedding_size = 64

            # 早期融合：在输入阶段就融合原始特征和embedding
            self.early_fusion = EarlyEmbeddingFusion(
                feature_dim=self.non_embedding_size,
                embedding_dim=embedding_dim,
                fusion_dim=input_size,
                fusion_method=fusion_method,
                attention_heads=attention_heads,
                attention_dropout=attention_dropout
            )

            # 融合后的特征直接输入到Transformer
            self.input_projection = nn.Sequential(
                nn.LayerNorm(input_size),
                nn.ReLU(),
                nn.Dropout(0.1)
            )
        else:
            # 原始方式：所有特征一起处理（不包含embedding特征）
            self.input_projection = nn.Sequential(
                nn.LayerNorm(input_size),
                nn.ReLU(),
                nn.Dropout(0.1)
            )

        # 添加线性层将input_size映射到hidden_size
        self.dimension_projection = nn.Linear(input_size, hidden_size)

        self.transformer = nn.TransformerEncoderLayer(
            d_model=hidden_size,  # 使用hidden_size而不是input_size
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.1
        )
        self.lstm = nn.LSTM(hidden_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 25)
        self.fc1 = nn.Linear(25, output_size)
        self.num_layers = num_layers
        self.hidden_size = hidden_size

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LSTM):
                for name, param in module.named_parameters():
                    if 'weight' in name:
                        nn.init.xavier_uniform_(param)
                    elif 'bias' in name:
                        nn.init.zeros_(param)

    def forward(self, x, embedding_features=None):
        if self.use_embedding_fusion and embedding_features is not None:
            # 早期融合：在输入阶段就融合原始特征和embedding
            batch_size, seq_len, _ = x.shape

            # 分离非embedding特征和embedding特征
            non_embedding_features = x[:, :, :self.non_embedding_size]  # [batch_size, seq_len, non_embedding_size]

            # 保留embedding的时间步维度，不再池化
            # embedding_features已经是 [batch_size, seq_len, embedding_dim]

            # 对整个序列进行融合
            fused_x = self.early_fusion(non_embedding_features, embedding_features)  # [batch_size, seq_len, input_size]

            # 应用输入投影
            fused_x = self.input_projection(fused_x)
        else:
            # 原始方式：只处理非embedding特征
            if self.use_embedding_fusion:
                # 如果使用embedding融合但不提供embedding特征，只使用非embedding特征
                x = x[:, :, :self.non_embedding_size]  # 只取非embedding特征

            fused_x = self.input_projection(x)

        # 将input_size投影到hidden_size
        x = self.dimension_projection(fused_x)

        # Transformer处理
        x = self.transformer(x)

        # LSTM处理
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = out[:, -1, :]
        out1 = self.fc(out)
        out = self.fc1(out1)
        return out, out1


class EarlyEmbeddingFusion(nn.Module):
    def __init__(self, feature_dim, embedding_dim, fusion_dim, fusion_method="attention",
                 attention_heads=4, attention_dropout=0.1):
        super(EarlyEmbeddingFusion, self).__init__()
        self.feature_dim = feature_dim
        self.embedding_dim = embedding_dim
        self.fusion_dim = fusion_dim
        self.fusion_method = fusion_method

        if fusion_method == "attention" or fusion_method == "reverse_attention" or fusion_method == "co_attention" or fusion_method == "attention_add":
            # 确保embed_dim能被num_heads整除
            adjusted_dim = ((fusion_dim + attention_heads - 1) // attention_heads) * attention_heads
            if adjusted_dim != fusion_dim:
                print(f"⚠️  调整fusion_dim从 {fusion_dim} 到 {adjusted_dim} 以适配 {attention_heads} 个attention头")

            self.attention = nn.MultiheadAttention(
                embed_dim=adjusted_dim,
                num_heads=attention_heads,
                batch_first=True,
                dropout=attention_dropout
            )
            # 添加一个投影层将调整后的维度映射回原始fusion_dim
            self.attention_proj = nn.Linear(adjusted_dim, fusion_dim)
            self.feature_proj = nn.Linear(feature_dim, adjusted_dim)
            self.embedding_proj = nn.Linear(embedding_dim, adjusted_dim)

            # 对于co_attention，需要融合两次attention的结果
            if fusion_method == "co_attention":
                # 将两次attention的结果融合（通过concat然后线性层）
                self.co_attention_fusion = nn.Linear(adjusted_dim * 2, fusion_dim)

            # 对于attention_add，需要将原始特征投影到fusion_dim以便相加
            if fusion_method == "attention_add":
                self.feature_to_fusion = nn.Linear(feature_dim, fusion_dim)
        elif fusion_method == "concat":
            self.fusion_layer = nn.Linear(feature_dim + embedding_dim, fusion_dim)
        elif fusion_method == "add":
            assert feature_dim == embedding_dim, "Feature and embedding dimensions must be equal for addition"
            self.fusion_layer = nn.Linear(feature_dim, fusion_dim)
        else:
            raise ValueError(f"Unknown fusion method: {fusion_method}")

    def forward(self, features, embeddings):
        # features: [batch_size, seq_len, feature_dim] 或 [batch_size, feature_dim]
        # embeddings: [batch_size, seq_len, embedding_dim] 或 [batch_size, embedding_dim]

        # 判断是否有时间维度
        has_time_dim = len(features.shape) == 3
        if not has_time_dim:
            # 如果没有时间维度，添加时间维度以便统一处理
            features = features.unsqueeze(1)  # [batch_size, 1, feature_dim]
            embeddings = embeddings.unsqueeze(1)  # [batch_size, 1, embedding_dim]

        batch_size, seq_len, _ = features.shape

        if self.fusion_method == "attention":
            # Project features and embeddings to the adjusted dimension
            feat_proj = self.feature_proj(features)  # [batch_size, seq_len, adjusted_dim]
            emb_proj = self.embedding_proj(embeddings)  # [batch_size, seq_len, adjusted_dim]

            # Self-attention between features and embeddings
            # Q来自原始特征，KV来自embedding
            fused_adjusted, _ = self.attention(feat_proj, emb_proj, emb_proj)  # [batch_size, seq_len, adjusted_dim]
            # Project back to original fusion_dim
            fused = self.attention_proj(fused_adjusted)  # [batch_size, seq_len, fusion_dim]
            return fused  # [batch_size, seq_len, fusion_dim]

        elif self.fusion_method == "reverse_attention":
            # Project features and embeddings to the adjusted dimension
            feat_proj = self.feature_proj(features)  # [batch_size, seq_len, adjusted_dim]
            emb_proj = self.embedding_proj(embeddings)  # [batch_size, seq_len, adjusted_dim]

            # Reverse attention: Q来自embedding，KV来自原始特征
            fused_adjusted, _ = self.attention(emb_proj, feat_proj, feat_proj)  # [batch_size, seq_len, adjusted_dim]
            # Project back to original fusion_dim
            fused = self.attention_proj(fused_adjusted)  # [batch_size, seq_len, fusion_dim]
            return fused  # [batch_size, seq_len, fusion_dim]

        elif self.fusion_method == "co_attention":
            # Project features and embeddings to the adjusted dimension
            feat_proj = self.feature_proj(features)  # [batch_size, seq_len, adjusted_dim]
            emb_proj = self.embedding_proj(embeddings)  # [batch_size, seq_len, adjusted_dim]

            # 第一次attention: 原始特征作为Q，embedding作为KV
            feat_attended, _ = self.attention(feat_proj, emb_proj, emb_proj)  # [batch_size, seq_len, adjusted_dim]

            # 第二次attention: embedding作为Q，原始特征作为KV
            emb_attended, _ = self.attention(emb_proj, feat_proj, feat_proj)  # [batch_size, seq_len, adjusted_dim]

            # 融合两次attention的结果
            combined = torch.cat([feat_attended, emb_attended], dim=-1)  # [batch_size, seq_len, adjusted_dim * 2]
            fused = self.co_attention_fusion(combined)  # [batch_size, seq_len, fusion_dim]
            return fused  # [batch_size, seq_len, fusion_dim]

        elif self.fusion_method == "concat":
            # Concatenate features and embeddings along feature dimension
            combined = torch.cat([features, embeddings], dim=-1)  # [batch_size, seq_len, feature_dim + embedding_dim]
            # 对每个时间步应用fusion_layer
            fused = self.fusion_layer(combined)  # [batch_size, seq_len, fusion_dim]
            return fused

        elif self.fusion_method == "add":
            # Add features and embeddings
            added = features + embeddings  # [batch_size, seq_len, feature_dim] (assuming feature_dim == embedding_dim)
            # 对每个时间步应用fusion_layer
            fused = self.fusion_layer(added)  # [batch_size, seq_len, fusion_dim]
            return fused

        elif self.fusion_method == "attention_add":
            # Project features and embeddings to the adjusted dimension
            feat_proj = self.feature_proj(features)  # [batch_size, seq_len, adjusted_dim]
            emb_proj = self.embedding_proj(embeddings)  # [batch_size, seq_len, adjusted_dim]

            # Attention: Q来自原始特征，KV来自embedding
            fused_adjusted, _ = self.attention(feat_proj, emb_proj, emb_proj)  # [batch_size, seq_len, adjusted_dim]
            # Project back to original fusion_dim
            fused_attended = self.attention_proj(fused_adjusted)  # [batch_size, seq_len, fusion_dim]

            # 将原始特征投影到fusion_dim
            features_proj = self.feature_to_fusion(features)  # [batch_size, seq_len, fusion_dim]

            # 将attention结果与原始特征相加
            fused = fused_attended + features_proj  # [batch_size, seq_len, fusion_dim]
            return fused  # [batch_size, seq_len, fusion_dim]


class CCLFusion(nn.Module):
    """
    CCL融合方法：提取单模态特征 -> MKD分解 -> 拼接 -> 投影
    返回融合后的特征和decomposition_features（用于计算Lk损失）
    支持消融实验：可以通过参数控制各组件的启用/禁用
    """

    def __init__(self, feature_dim, embedding_dim, fusion_dim, num_heads=8, dropout=0.1,
                 use_component_P=True, use_component_G=True,
                 use_component_C=True, use_component_S=True):
        super(CCLFusion, self).__init__()
        self.feature_dim = feature_dim
        self.embedding_dim = embedding_dim
        self.fusion_dim = fusion_dim
        self.use_component_P = use_component_P
        self.use_component_G = use_component_G
        self.use_component_C = use_component_C
        self.use_component_S = use_component_S

        # 计算实际使用的组件数量
        num_components = sum([use_component_P, use_component_G, use_component_C, use_component_S])
        if num_components == 0:
            raise ValueError("至少需要启用一个CCL组件（P、G、C或S）")

        # 单模态特征提取器
        self.feature_extractor = UnimodalFeatureExtractor(
            input_dim=feature_dim,
            output_dim=fusion_dim,
            use_temporal_encoder=True
        )

        self.embedding_extractor = UnimodalFeatureExtractor(
            input_dim=embedding_dim,
            output_dim=fusion_dim,
            use_temporal_encoder=True
        )

        # MKD分解模块（传递组件启用参数）
        self.mkd_decomposition = MKDDecomposition(
            feature_dim=fusion_dim,
            num_heads=num_heads,
            use_component_P=use_component_P,
            use_component_G=use_component_G,
            use_component_C=use_component_C,
            use_component_S=use_component_S
        )

        # 将知识组件拼接后的高维特征压缩回 fusion_dim
        # 根据实际启用的组件数量动态调整输入维度
        self.decomposition_projection = nn.Sequential(
            nn.Linear(fusion_dim * num_components, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

    def forward(self, features, embeddings):
        """
        features: [batch_size, seq_len, feature_dim]
        embeddings: [batch_size, seq_len, embedding_dim]
        返回: (fused_features, decomposition_features)
        fused_features: [batch_size, seq_len, fusion_dim]
        decomposition_features: dict包含 Fg, Fp, P, G, C, S
        """
        # 判断是否有时间维度
        has_time_dim = len(features.shape) == 3
        if not has_time_dim:
            # 如果没有时间维度，添加时间维度以便统一处理
            features = features.unsqueeze(1)  # [batch_size, 1, feature_dim]
            embeddings = embeddings.unsqueeze(1)  # [batch_size, 1, embedding_dim]

        # 提取单模态特征（保持三维结构）
        Fg_3d = self.feature_extractor(features)  # [B, T, fusion_dim]
        Fp_3d = self.embedding_extractor(embeddings)  # [B, T, fusion_dim]

        # MKD分解（使用三维输入）
        P_3d, G_3d, C_3d, S_3d = self.mkd_decomposition(Fg_3d, Fp_3d)  # 每个都是 [B, T, fusion_dim]

        # 根据启用的组件拼接分解后的信息
        components_to_cat = []
        if self.use_component_P:
            components_to_cat.append(P_3d)
        if self.use_component_G:
            components_to_cat.append(G_3d)
        if self.use_component_C:
            components_to_cat.append(C_3d)
        if self.use_component_S:
            components_to_cat.append(S_3d)
        
        decomposed_features = torch.cat(components_to_cat, dim=2)  # [B, T, num_components*fusion_dim]

        # 投影回 fusion_dim，保持后续模块的输入维度一致
        fused_features = self.decomposition_projection(decomposed_features)  # [B, T, fusion_dim]

        # 返回分解特征用于损失计算（保持三维格式）
        decomposition_features = {
            'Fg': Fg_3d,  # [B, T, fusion_dim]
            'Fp': Fp_3d,  # [B, T, fusion_dim]
            'P': P_3d,  # [B, T, fusion_dim]
            'G': G_3d,  # [B, T, fusion_dim]
            'C': C_3d,  # [B, T, fusion_dim]
            'S': S_3d  # [B, T, fusion_dim]
        }

        return fused_features, decomposition_features


# ====================== 融合Embedding的Informer模型 ======================
class EmbeddingFusionInformer(nn.Module):
    def __init__(self, input_size, embedding_dim=64, d_model=512, n_heads=8, e_layers=3, d_layers=2,
                 d_ff=512, dropout=0.1, attn='prob', embed='fixed', freq='h', activation='gelu',
                 output_attention=False, distil=True, mix=True, fusion_method="attention",
                 use_embedding_fusion=True, output_size=2, attention_heads=4, attention_dropout=0.1):
        super(EmbeddingFusionInformer, self).__init__()

        self.use_embedding_fusion = use_embedding_fusion
        self.embedding_dim = embedding_dim
        self.d_model = d_model
        self.output_size = output_size

        if use_embedding_fusion:
            # 计算非embedding特征的维度
            self.non_embedding_size = input_size - 64  # 减去64个embedding特征
            self.embedding_size = 64

            # 创建embedding融合模块
            self.embedding_fusion = EarlyEmbeddingFusion(
                feature_dim=self.non_embedding_size,
                embedding_dim=embedding_dim,
                fusion_dim=d_model,
                fusion_method=fusion_method,
                attention_heads=attention_heads,
                attention_dropout=attention_dropout
            )

            # 输入投影层
            self.input_projection = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
        else:
            # 不使用embedding融合时，直接处理所有特征
            self.input_projection = nn.Sequential(
                nn.Linear(input_size, d_model),
                nn.LayerNorm(d_model),
                nn.ReLU(),
                nn.Dropout(dropout)
            )

        # 创建时间标记（用于Informer）
        # 对于分类任务，我们使用 TimeFeatureEmbedding 而不是 TemporalEmbedding
        # 这样可以避免索引越界问题（TimeFeatureEmbedding 使用线性层而不是嵌入表）
        if embed == 'fixed':
            # 如果使用 fixed embedding，需要切换到 timeF 来避免索引问题
            embed = 'timeF'

        # Informer编码器
        self.enc_embedding = DataEmbedding(d_model, d_model, embed, freq, dropout)

        # 创建时间标记（用于Informer）- 现在可以是任意浮点数
        self.time_mark = nn.Parameter(torch.randn(1, 1, 4))  # 时间特征维度，根据 freq='h' 应该是4

        # 注意力机制
        Attn = ProbAttention if attn == 'prob' else FullAttention

        # 编码器
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(Attn(False, 5, attention_dropout=dropout, output_attention=output_attention),
                                   d_model, n_heads, mix=False),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation
                ) for l in range(e_layers)
            ],
            [
                ConvLayer(d_model) for l in range(e_layers - 1)
            ] if distil else None,
            norm_layer=torch.nn.LayerNorm(d_model)
        )

        # 解码器（简化版，用于分类任务）
        self.decoder = Decoder(
            [
                DecoderLayer(
                    AttentionLayer(Attn(True, 5, attention_dropout=dropout, output_attention=False),
                                   d_model, n_heads, mix=mix),
                    AttentionLayer(FullAttention(False, 5, attention_dropout=dropout, output_attention=False),
                                   d_model, n_heads, mix=False),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation,
                )
                for l in range(d_layers)
            ],
            norm_layer=torch.nn.LayerNorm(d_model)
        )

        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, d_model // 4),
            nn.LayerNorm(d_model // 4),
            nn.ReLU(),
            nn.Dropout(dropout // 2),
            nn.Linear(d_model // 4, output_size)
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x, embedding_features=None):
        batch_size, seq_len, _ = x.shape

        if self.use_embedding_fusion and embedding_features is not None:
            # 分离非embedding特征和embedding特征
            non_embedding_features = x[:, :, :self.non_embedding_size]  # [batch_size, seq_len, non_embedding_size]

            # 保留embedding的时间步维度，不再池化
            # embedding_features已经是 [batch_size, seq_len, embedding_dim]

            # 对整个序列进行融合
            fused_x = self.embedding_fusion(non_embedding_features,
                                            embedding_features)  # [batch_size, seq_len, d_model]

            # 应用输入投影
            fused_x = self.input_projection(fused_x)
        else:
            # 原始方式：只处理非embedding特征
            if self.use_embedding_fusion:
                x = x[:, :, :self.non_embedding_size]  # 只取非embedding特征

            fused_x = self.input_projection(x)

        # 创建时间标记
        time_mark = self.time_mark.expand(batch_size, seq_len, -1)

        # Informer编码
        enc_out = self.enc_embedding(fused_x, time_mark)
        enc_out, attns = self.encoder(enc_out)

        # 使用编码器输出进行分类
        # 取最后一个时间步的输出
        last_output = enc_out[:, -1, :]  # [batch_size, d_model]

        # 分类
        output = self.classifier(last_output)  # [batch_size, output_size]

        # 为了兼容性，返回一个额外的输出
        out1 = torch.zeros(batch_size, 25).to(x.device)  # 创建一个占位符输出

        return output, out1


# ====================== Informer-LSTM模型 ======================
class InformerLSTMModel(nn.Module):
    def __init__(self, input_size, embedding_dim=64, d_model=512, n_heads=8, e_layers=3, d_layers=2,
                 d_ff=512, dropout=0.1, attn='prob', embed='fixed', freq='h', activation='gelu',
                 output_attention=False, distil=True, mix=True, fusion_method="attention",
                 use_embedding_fusion=True, output_size=2, attention_heads=4, attention_dropout=0.1,
                 hidden_size=100, num_layers=2, ccl_fusion_alpha=0.5,
                 use_component_P=True, use_component_G=True, use_component_C=True, use_component_S=True):
        super(InformerLSTMModel, self).__init__()

        self.use_embedding_fusion = use_embedding_fusion
        self.embedding_dim = embedding_dim
        self.d_model = d_model
        self.output_size = output_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.fusion_method = fusion_method
        self.alpha = ccl_fusion_alpha  # 用于CCL_FUSION的损失权重
        self.use_component_P = use_component_P
        self.use_component_G = use_component_G
        self.use_component_C = use_component_C
        self.use_component_S = use_component_S

        if use_embedding_fusion:
            # 计算非embedding特征的维度
            self.non_embedding_size = input_size - 64  # 减去64个embedding特征
            self.embedding_size = 64

            # 检查是否使用CCL_FUSION
            if fusion_method == "CCL_FUSION":
                # 使用CCL融合方法
                self.ccl_fusion = CCLFusion(
                    feature_dim=self.non_embedding_size,
                    embedding_dim=embedding_dim,
                    fusion_dim=d_model,
                    num_heads=attention_heads,
                    dropout=dropout,
                    use_component_P=use_component_P,
                    use_component_G=use_component_G,
                    use_component_C=use_component_C,
                    use_component_S=use_component_S
                )
                # 输入投影层
                self.input_projection = nn.Sequential(
                    nn.LayerNorm(d_model),
                    nn.ReLU(),
                    nn.Dropout(dropout)
                )
            else:
                # 创建embedding融合模块
                self.embedding_fusion = EarlyEmbeddingFusion(
                    feature_dim=self.non_embedding_size,
                    embedding_dim=embedding_dim,
                    fusion_dim=d_model,
                    fusion_method=fusion_method,
                    attention_heads=attention_heads,
                    attention_dropout=attention_dropout
                )

                # 输入投影层
                self.input_projection = nn.Sequential(
                    nn.LayerNorm(d_model),
                    nn.ReLU(),
                    nn.Dropout(dropout)
                )
        else:
            # 不使用embedding融合时，直接处理所有特征
            self.input_projection = nn.Sequential(
                nn.Linear(input_size, d_model),
                nn.LayerNorm(d_model),
                nn.ReLU(),
                nn.Dropout(dropout)
            )

        # 创建时间标记（用于Informer）
        if embed == 'fixed':
            embed = 'timeF'

        # Informer编码器
        self.enc_embedding = DataEmbedding(d_model, d_model, embed, freq, dropout)

        # 创建时间标记（用于Informer）
        self.time_mark = nn.Parameter(torch.randn(1, 1, 4))  # 时间特征维度，根据 freq='h' 应该是4

        # 注意力机制
        Attn = ProbAttention if attn == 'prob' else FullAttention

        # 编码器
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(Attn(False, 5, attention_dropout=dropout, output_attention=output_attention),
                                   d_model, n_heads, mix=False),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation
                ) for l in range(e_layers)
            ],
            [
                ConvLayer(d_model) for l in range(e_layers - 1)
            ] if distil else None,
            norm_layer=torch.nn.LayerNorm(d_model)
        )

        # LSTM层：接收Informer编码器的输出
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )

        # 分类头
        # self.classifier = nn.Sequential(
        #     nn.Linear(hidden_size * 2, hidden_size),  # *2 因为双向LSTM
        #     nn.LayerNorm(hidden_size),
        #     nn.ReLU(),
        #     nn.Dropout(dropout),
        #     nn.Linear(hidden_size, hidden_size // 2),
        #     nn.LayerNorm(hidden_size // 2),
        #     nn.ReLU(),
        #     nn.Dropout(dropout // 2),
        #     nn.Linear(hidden_size // 2, output_size)
        # )
        self.classifier = nn.Linear(hidden_size * 2, output_size)  # *2 因为双向LSTM

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LSTM):
                for name, param in module.named_parameters():
                    if 'weight' in name:
                        nn.init.xavier_uniform_(param)
                    elif 'bias' in name:
                        nn.init.zeros_(param)

    def forward(self, x, embedding_features=None):
        batch_size, seq_len, _ = x.shape

        if self.use_embedding_fusion and embedding_features is not None:
            # 分离非embedding特征和embedding特征
            non_embedding_features = x[:, :, :self.non_embedding_size]  # [batch_size, seq_len, non_embedding_size]

            # 检查是否使用CCL_FUSION
            if self.fusion_method == "CCL_FUSION":
                # 使用CCL融合方法，返回融合特征和分解特征
                fused_x, decomposition_features = self.ccl_fusion(non_embedding_features, embedding_features)
                # 应用输入投影
                fused_x = self.input_projection(fused_x)
            else:
                # 对整个序列进行融合
                fused_x = self.embedding_fusion(non_embedding_features,
                                                embedding_features)  # [batch_size, seq_len, d_model]

                # 应用输入投影
                fused_x = self.input_projection(fused_x)
        else:
            # 原始方式：只处理非embedding特征
            if self.use_embedding_fusion:
                x = x[:, :, :self.non_embedding_size]  # 只取非embedding特征

            fused_x = self.input_projection(x)

        # 创建时间标记
        time_mark = self.time_mark.expand(batch_size, seq_len, -1)

        # Informer编码
        enc_out = self.enc_embedding(fused_x, time_mark)
        enc_out, attns = self.encoder(enc_out)  # [batch_size, seq_len, d_model]

        # LSTM处理：接收Informer编码器的输出
        lstm_out, (h_n, c_n) = self.lstm(enc_out)  # [batch_size, seq_len, hidden_size * 2]

        # 取最后一个时间步的输出
        last_output = lstm_out[:, -1, :]  # [batch_size, hidden_size * 2]

        # 分类
        output = self.classifier(last_output)  # [batch_size, output_size]

        # 为了兼容性，返回一个额外的输出
        out1 = torch.zeros(batch_size, 25).to(x.device)  # 创建一个占位符输出

        # 如果使用CCL_FUSION，返回分解特征用于损失计算
        if self.use_embedding_fusion and embedding_features is not None and self.fusion_method == "CCL_FUSION":
            return output, out1, decomposition_features
        else:
            return output, out1


# ====================== Informer_Fusion_LSTM模型 ======================
class InformerFusionLSTMModel(nn.Module):
    """
    新模型：原始特征和embedding分别通过Informer的编码器进行处理，
    两个处理后的特征做融合，融合后的特征经过LSTM最后得到结果
    """

    def __init__(self, input_size, embedding_dim=64, d_model=512, n_heads=8, e_layers=3, d_layers=2,
                 d_ff=512, dropout=0.1, attn='prob', embed='fixed', freq='h', activation='gelu',
                 output_attention=False, distil=True, mix=True, fusion_method="attention",
                 use_embedding_fusion=True, output_size=2, attention_heads=4, attention_dropout=0.1,
                 hidden_size=100, num_layers=2):
        super(InformerFusionLSTMModel, self).__init__()

        self.use_embedding_fusion = use_embedding_fusion
        self.embedding_dim = embedding_dim
        self.d_model = d_model
        self.output_size = output_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        if use_embedding_fusion:
            # 计算非embedding特征的维度
            self.non_embedding_size = input_size - 64  # 减去64个embedding特征
            self.embedding_size = 64

            # 原始特征的投影层（投影到d_model以便通过Informer编码器）
            self.feature_projection = nn.Sequential(
                nn.Linear(self.non_embedding_size, d_model),
                nn.LayerNorm(d_model),
                nn.ReLU(),
                nn.Dropout(dropout)
            )

            # Embedding特征的投影层（投影到d_model以便通过Informer编码器）
            self.embedding_projection = nn.Sequential(
                nn.Linear(embedding_dim, d_model),
                nn.LayerNorm(d_model),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
        else:
            # 不使用embedding融合时，直接处理所有特征
            self.feature_projection = nn.Sequential(
                nn.Linear(input_size, d_model),
                nn.LayerNorm(d_model),
                nn.ReLU(),
                nn.Dropout(dropout)
            )

        # 创建时间标记（用于Informer）
        if embed == 'fixed':
            embed = 'timeF'

        # 原始特征的Informer编码器
        self.feature_enc_embedding = DataEmbedding(d_model, d_model, embed, freq, dropout)

        # Embedding特征的Informer编码器（仅在use_embedding_fusion时使用）
        if use_embedding_fusion:
            self.embedding_enc_embedding = DataEmbedding(d_model, d_model, embed, freq, dropout)

        # 创建时间标记
        self.time_mark = nn.Parameter(torch.randn(1, 1, 4))  # 时间特征维度，根据 freq='h' 应该是4

        # 注意力机制
        Attn = ProbAttention if attn == 'prob' else FullAttention

        # 原始特征的编码器
        self.feature_encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(Attn(False, 5, attention_dropout=dropout, output_attention=output_attention),
                                   d_model, n_heads, mix=False),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation
                ) for l in range(e_layers)
            ],
            [
                ConvLayer(d_model) for l in range(e_layers - 1)
            ] if distil else None,
            norm_layer=torch.nn.LayerNorm(d_model)
        )

        # Embedding特征的编码器（仅在use_embedding_fusion时使用）
        if use_embedding_fusion:
            self.embedding_encoder = Encoder(
                [
                    EncoderLayer(
                        AttentionLayer(Attn(False, 5, attention_dropout=dropout, output_attention=output_attention),
                                       d_model, n_heads, mix=False),
                        d_model,
                        d_ff,
                        dropout=dropout,
                        activation=activation
                    ) for l in range(e_layers)
                ],
                [
                    ConvLayer(d_model) for l in range(e_layers - 1)
                ] if distil else None,
                norm_layer=torch.nn.LayerNorm(d_model)
            )

            # 融合模块：融合两个Informer编码器的输出
            self.fusion_module = EarlyEmbeddingFusion(
                feature_dim=d_model,
                embedding_dim=d_model,
                fusion_dim=d_model,
                fusion_method=fusion_method,
                attention_heads=attention_heads,
                attention_dropout=attention_dropout
            )

        # LSTM层：接收融合后的特征
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False
        )

        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),  # *2 因为双向LSTM
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.LayerNorm(hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout // 2),
            nn.Linear(hidden_size // 2, output_size)
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LSTM):
                for name, param in module.named_parameters():
                    if 'weight' in name:
                        nn.init.xavier_uniform_(param)
                    elif 'bias' in name:
                        nn.init.zeros_(param)

    def forward(self, x, embedding_features=None):
        batch_size, seq_len, _ = x.shape

        # 创建时间标记
        time_mark = self.time_mark.expand(batch_size, seq_len, -1)

        if self.use_embedding_fusion and embedding_features is not None:
            # 分离非embedding特征和embedding特征
            non_embedding_features = x[:, :, :self.non_embedding_size]  # [batch_size, seq_len, non_embedding_size]

            # 投影到d_model
            feature_proj = self.feature_projection(non_embedding_features)  # [batch_size, seq_len, d_model]
            embedding_proj = self.embedding_projection(embedding_features)  # [batch_size, seq_len, d_model]

            # 分别通过Informer编码器处理
            # 原始特征通过Informer编码器
            feature_enc = self.feature_enc_embedding(feature_proj, time_mark)
            feature_encoded, _ = self.feature_encoder(feature_enc)  # [batch_size, seq_len, d_model]

            # Embedding特征通过Informer编码器
            embedding_enc = self.embedding_enc_embedding(embedding_proj, time_mark)
            embedding_encoded, _ = self.embedding_encoder(embedding_enc)  # [batch_size, seq_len, d_model]

            # 融合两个编码器的输出
            fused_features = self.fusion_module(feature_encoded, embedding_encoded)  # [batch_size, seq_len, d_model]
        else:
            # 不使用embedding融合时，只处理原始特征
            feature_proj = self.feature_projection(x)  # [batch_size, seq_len, d_model]
            feature_enc = self.feature_enc_embedding(feature_proj, time_mark)
            fused_features, _ = self.feature_encoder(feature_enc)  # [batch_size, seq_len, d_model]

        # LSTM处理：接收融合后的特征
        lstm_out, (h_n, c_n) = self.lstm(fused_features)  # [batch_size, seq_len, hidden_size * 2]

        # 取最后一个时间步的输出
        last_output = lstm_out[:, -1, :]  # [batch_size, hidden_size * 2]

        # 分类
        output = self.classifier(last_output)  # [batch_size, output_size]

        # 为了兼容性，返回一个额外的输出
        out1 = torch.zeros(batch_size, 25).to(x.device)  # 创建一个占位符输出

        return output, out1


class ImprovedLSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout=0.3,
                 use_embedding_fusion=False, embedding_dim=64, fusion_method="attention",
                 attention_heads=4, attention_dropout=0.1, ccl_fusion_alpha=0.5,
                 use_component_P=True, use_component_G=True, use_component_C=True, use_component_S=True):
        super(ImprovedLSTMModel, self).__init__()

        self.use_embedding_fusion = use_embedding_fusion
        self.embedding_dim = embedding_dim
        self.fusion_method = fusion_method
        self.alpha = ccl_fusion_alpha  # 用于CCL_FUSION的损失权重
        self.use_component_P = use_component_P
        self.use_component_G = use_component_G
        self.use_component_C = use_component_C
        self.use_component_S = use_component_S

        # 分离embedding特征和其他特征
        if use_embedding_fusion:
            # 计算非embedding特征的维度
            # 根据实际数据，embedding特征有64个（A00-A63），其他都是非embedding特征
            self.non_embedding_size = input_size - 64  # 减去64个embedding特征
            self.embedding_size = 64

            # 检查是否使用CCL_FUSION
            if fusion_method == "CCL_FUSION":
                # 使用CCL融合方法
                self.ccl_fusion = CCLFusion(
                    feature_dim=self.non_embedding_size,
                    embedding_dim=embedding_dim,
                    fusion_dim=hidden_size,
                    num_heads=attention_heads,
                    dropout=dropout,
                    use_component_P=use_component_P,
                    use_component_G=use_component_G,
                    use_component_C=use_component_C,
                    use_component_S=use_component_S
                )
                # 融合后的特征直接输入到LSTM
                self.input_projection = nn.Sequential(
                    nn.LayerNorm(hidden_size),
                    nn.ReLU(),
                    nn.Dropout(dropout)
                )
            else:
                # 早期融合：在输入阶段就融合原始特征和embedding
                self.early_fusion = EarlyEmbeddingFusion(
                    feature_dim=self.non_embedding_size,
                    embedding_dim=embedding_dim,
                    fusion_dim=hidden_size,
                    fusion_method=fusion_method,
                    attention_heads=attention_heads,
                    attention_dropout=attention_dropout
                )

                # 融合后的特征直接输入到LSTM
                self.input_projection = nn.Sequential(
                    nn.LayerNorm(hidden_size),
                    nn.ReLU(),
                    nn.Dropout(dropout)
                )
        else:
            # 原始方式：所有特征一起处理（不包含embedding特征）
            self.input_projection = nn.Sequential(
                nn.Linear(input_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout)
            )

        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False
        )

        # 分类器：使用LSTM输出
        self.classifier = nn.Linear(hidden_size, 2)

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LSTM):
                for name, param in module.named_parameters():
                    if 'weight' in name:
                        nn.init.xavier_uniform_(param)
                    elif 'bias' in name:
                        nn.init.zeros_(param)

    def forward(self, x, embedding_features=None):
        if self.use_embedding_fusion and embedding_features is not None:
            # 早期融合：在输入阶段就融合原始特征和embedding
            batch_size, seq_len, _ = x.shape

            # 分离非embedding特征和embedding特征
            # x的形状是 [batch_size, seq_len, input_size]
            # 前non_embedding_size个特征是非embedding特征，后64个是embedding特征
            non_embedding_features = x[:, :, :self.non_embedding_size]  # [batch_size, seq_len, non_embedding_size]

            # 保留embedding的时间步维度，不再池化
            # embedding_features已经是 [batch_size, seq_len, embedding_dim]

            # 检查是否使用CCL_FUSION
            if self.fusion_method == "CCL_FUSION":
                # 使用CCL融合方法，返回融合特征和分解特征
                fused_x, decomposition_features = self.ccl_fusion(non_embedding_features, embedding_features)
                # 应用输入投影
                fused_x = self.input_projection(fused_x)

                # LSTM处理
                lstm_out, (h_n, c_n) = self.lstm(fused_x)
                last_output = lstm_out[:, -1, :]  # [batch_size, hidden_size * 2]

                # 分类 - 输出2个类别的logits
                output = self.classifier(last_output)  # [batch_size, 2]
                # 为了兼容性，返回一个额外的输出（类似于TransformerLSTMModel）
                out1 = torch.zeros(batch_size, 25).to(x.device)  # 创建一个占位符输出

                # 返回分解特征用于损失计算
                return output, out1, decomposition_features
            else:
                # 对整个序列进行融合
                fused_x = self.early_fusion(non_embedding_features,
                                            embedding_features)  # [batch_size, seq_len, hidden_size]

                # 应用输入投影
                fused_x = self.input_projection(fused_x)

                # LSTM处理
                lstm_out, (h_n, c_n) = self.lstm(fused_x)
                last_output = lstm_out[:, -1, :]  # [batch_size, hidden_size * 2]

                # 分类 - 输出2个类别的logits
                output = self.classifier(last_output)  # [batch_size, 2]
                # 为了兼容性，返回一个额外的输出（类似于TransformerLSTMModel）
                out1 = torch.zeros(batch_size, 25).to(x.device)  # 创建一个占位符输出
        else:
            # 原始方式：只处理非embedding特征
            if self.use_embedding_fusion:
                # 如果使用embedding融合但不提供embedding特征，只使用非embedding特征
                x = x[:, :, :self.non_embedding_size]  # 只取非embedding特征

            x = self.input_projection(x)
            lstm_out, (h_n, c_n) = self.lstm(x)
            last_output = lstm_out[:, -1, :]
            # 分类 - 输出2个类别的logits
            output = self.classifier(last_output)  # [batch_size, 2]
            # 为了兼容性，返回一个额外的输出（类似于TransformerLSTMModel）
            batch_size = x.size(0)
            out1 = torch.zeros(batch_size, 25).to(x.device)  # 创建一个占位符输出

        return output, out1


# ====================== 基础LSTM模型（单向LSTM）======================
class BaseLSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout=0.3,
                 use_embedding_fusion=False, embedding_dim=64, fusion_method="attention",
                 attention_heads=4, attention_dropout=0.1):
        super(BaseLSTMModel, self).__init__()

        self.use_embedding_fusion = use_embedding_fusion
        self.embedding_dim = embedding_dim

        # 分离embedding特征和其他特征
        if use_embedding_fusion:
            # 计算非embedding特征的维度
            # 根据实际数据，embedding特征有64个（A00-A63），其他都是非embedding特征
            self.non_embedding_size = input_size - 64  # 减去64个embedding特征
            self.embedding_size = 64

            # 早期融合：在输入阶段就融合原始特征和embedding
            self.early_fusion = EarlyEmbeddingFusion(
                feature_dim=self.non_embedding_size,
                embedding_dim=embedding_dim,
                fusion_dim=hidden_size,
                fusion_method=fusion_method,
                attention_heads=attention_heads,
                attention_dropout=attention_dropout
            )

            # 融合后的特征直接输入到LSTM
            self.input_projection = nn.Sequential(
                nn.LayerNorm(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
        else:
            # 原始方式：所有特征一起处理（不包含embedding特征）
            self.input_projection = nn.Sequential(
                nn.Linear(input_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout)
            )

        # 基础单向LSTM（不使用双向）
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False  # 单向LSTM
        )

        # 分类器：使用LSTM输出（单向LSTM输出维度是hidden_size，不是hidden_size * 2）
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.LayerNorm(hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout // 2),
            nn.Linear(hidden_size // 2, 2)  # 2个类别的输出
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LSTM):
                for name, param in module.named_parameters():
                    if 'weight' in name:
                        nn.init.xavier_uniform_(param)
                    elif 'bias' in name:
                        nn.init.zeros_(param)

    def forward(self, x, embedding_features=None):
        if self.use_embedding_fusion and embedding_features is not None:
            # 早期融合：在输入阶段就融合原始特征和embedding
            batch_size, seq_len, _ = x.shape

            # 分离非embedding特征和embedding特征
            # x的形状是 [batch_size, seq_len, input_size]
            # 前non_embedding_size个特征是非embedding特征，后64个是embedding特征
            non_embedding_features = x[:, :, :self.non_embedding_size]  # [batch_size, seq_len, non_embedding_size]

            # 保留embedding的时间步维度，不再池化
            # embedding_features已经是 [batch_size, seq_len, embedding_dim]

            # 对整个序列进行融合
            fused_x = self.early_fusion(non_embedding_features,
                                        embedding_features)  # [batch_size, seq_len, hidden_size]

            # 应用输入投影
            fused_x = self.input_projection(fused_x)

            # LSTM处理
            lstm_out, (h_n, c_n) = self.lstm(fused_x)
            last_output = lstm_out[:, -1, :]  # [batch_size, hidden_size]（单向LSTM）

            # 分类 - 输出2个类别的logits
            output = self.classifier(last_output)  # [batch_size, 2]
            # 为了兼容性，返回一个额外的输出（类似于TransformerLSTMModel）
            out1 = torch.zeros(batch_size, 25).to(x.device)  # 创建一个占位符输出
        else:
            # 原始方式：只处理非embedding特征
            if self.use_embedding_fusion:
                # 如果使用embedding融合但不提供embedding特征，只使用非embedding特征
                x = x[:, :, :self.non_embedding_size]  # 只取非embedding特征

            x = self.input_projection(x)
            lstm_out, (h_n, c_n) = self.lstm(x)
            last_output = lstm_out[:, -1, :]  # [batch_size, hidden_size]（单向LSTM）
            # 分类 - 输出2个类别的logits
            output = self.classifier(last_output)  # [batch_size, 2]
            # 为了兼容性，返回一个额外的输出（类似于TransformerLSTMModel）
            batch_size = x.size(0)
            out1 = torch.zeros(batch_size, 25).to(x.device)  # 创建一个占位符输出

        return output, out1


# ====================== Encoder_Fusion_LSTM模型 ======================
class EncoderFusionLSTMModel(nn.Module):
    """
    新模型：原始特征和embedding分别经过TransformerEncoderLayer，
    然后进行融合，融合后经过LSTM最后经过分类层得到结果
    """

    def __init__(self, input_size, hidden_size, num_layers, output_size, nhead=4, dim_feedforward=128,
                 use_embedding_fusion=False, embedding_dim=64, fusion_method="attention",
                 attention_heads=4, attention_dropout=0.1, dropout=0.1):
        super(EncoderFusionLSTMModel, self).__init__()

        self.use_embedding_fusion = use_embedding_fusion
        self.embedding_dim = embedding_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        if use_embedding_fusion:
            # 计算非embedding特征的维度
            self.non_embedding_size = input_size - 64  # 减去64个embedding特征
            self.embedding_size = 64

            # 原始特征的投影层（投影到hidden_size以便通过TransformerEncoderLayer）
            self.feature_projection = nn.Sequential(
                nn.Linear(self.non_embedding_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout)
            )

            # Embedding特征的投影层（投影到hidden_size以便通过TransformerEncoderLayer）
            self.embedding_projection = nn.Sequential(
                nn.Linear(embedding_dim, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout)
            )

            # 原始特征的TransformerEncoderLayer
            self.feature_transformer_encoder = nn.TransformerEncoderLayer(
                d_model=hidden_size,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                batch_first=True
            )

            # Embedding特征的TransformerEncoderLayer
            self.embedding_transformer_encoder = nn.TransformerEncoderLayer(
                d_model=hidden_size,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                batch_first=True
            )

            # 融合模块：融合两个TransformerEncoderLayer的输出
            self.fusion_module = EarlyEmbeddingFusion(
                feature_dim=hidden_size,
                embedding_dim=hidden_size,
                fusion_dim=hidden_size,
                fusion_method=fusion_method,
                attention_heads=attention_heads,
                attention_dropout=attention_dropout
            )
        else:
            # 不使用embedding融合时，直接处理所有特征
            self.feature_projection = nn.Sequential(
                nn.Linear(input_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout)
            )

            # 原始特征的TransformerEncoderLayer
            self.feature_transformer_encoder = nn.TransformerEncoderLayer(
                d_model=hidden_size,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                batch_first=True
            )

        # LSTM层：接收融合后的特征
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )

        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),  # *2 因为双向LSTM
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.LayerNorm(hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout // 2),
            nn.Linear(hidden_size // 2, output_size)
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LSTM):
                for name, param in module.named_parameters():
                    if 'weight' in name:
                        nn.init.xavier_uniform_(param)
                    elif 'bias' in name:
                        nn.init.zeros_(param)

    def forward(self, x, embedding_features=None):
        batch_size, seq_len, _ = x.shape

        if self.use_embedding_fusion and embedding_features is not None:
            # 分离非embedding特征和embedding特征
            non_embedding_features = x[:, :, :self.non_embedding_size]  # [batch_size, seq_len, non_embedding_size]

            # 投影到hidden_size
            feature_proj = self.feature_projection(non_embedding_features)  # [batch_size, seq_len, hidden_size]
            embedding_proj = self.embedding_projection(embedding_features)  # [batch_size, seq_len, hidden_size]

            # 分别通过TransformerEncoderLayer处理
            # 原始特征通过TransformerEncoderLayer
            feature_encoded = self.feature_transformer_encoder(feature_proj)  # [batch_size, seq_len, hidden_size]

            # Embedding特征通过TransformerEncoderLayer
            embedding_encoded = self.embedding_transformer_encoder(embedding_proj)  # [batch_size, seq_len, hidden_size]

            # 融合两个编码器的输出
            fused_features = self.fusion_module(feature_encoded,
                                                embedding_encoded)  # [batch_size, seq_len, hidden_size]
        else:
            # 不使用embedding融合时，只处理原始特征
            feature_proj = self.feature_projection(x)  # [batch_size, seq_len, hidden_size]
            fused_features = self.feature_transformer_encoder(feature_proj)  # [batch_size, seq_len, hidden_size]

        # LSTM处理：接收融合后的特征
        lstm_out, (h_n, c_n) = self.lstm(fused_features)  # [batch_size, seq_len, hidden_size * 2]

        # 取最后一个时间步的输出
        last_output = lstm_out[:, -1, :]  # [batch_size, hidden_size * 2]

        # 分类
        output = self.classifier(last_output)  # [batch_size, output_size]

        # 为了兼容性，返回一个额外的输出
        out1 = torch.zeros(batch_size, 25).to(x.device)  # 创建一个占位符输出

        return output, out1


# ====================== SingleEncoderFusionLSTMModel模型 ======================
class SingleEncoderFusionLSTMModel(nn.Module):
    """
    新模型：原始特征和embedding特征中只有一个经过TransformerEncoderLayer处理，
    处理后的特征与另一个未处理的特征融合，融合后经过LSTM最后经过分类层得到结果
    """

    def __init__(self, input_size, hidden_size, num_layers, output_size, nhead=4, dim_feedforward=128,
                 use_embedding_fusion=False, embedding_dim=64, fusion_method="attention",
                 attention_heads=4, attention_dropout=0.1, dropout=0.1, encode_feature=True):
        """
        encode_feature: True表示原始特征经过TransformerEncoderLayer，False表示embedding特征经过TransformerEncoderLayer
        """
        super(SingleEncoderFusionLSTMModel, self).__init__()

        self.use_embedding_fusion = use_embedding_fusion
        self.embedding_dim = embedding_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.encode_feature = encode_feature  # True: 原始特征经过编码器, False: embedding特征经过编码器

        if use_embedding_fusion:
            # 计算非embedding特征的维度
            self.non_embedding_size = input_size - 64  # 减去64个embedding特征
            self.embedding_size = 64

            # 原始特征的投影层（投影到hidden_size以便通过TransformerEncoderLayer或直接融合）
            self.feature_projection = nn.Sequential(
                nn.Linear(self.non_embedding_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout)
            )

            # Embedding特征的投影层（投影到hidden_size以便通过TransformerEncoderLayer或直接融合）
            self.embedding_projection = nn.Sequential(
                nn.Linear(embedding_dim, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout)
            )

            # 根据encode_feature决定哪个特征经过TransformerEncoderLayer
            if encode_feature:
                # 原始特征经过TransformerEncoderLayer
                self.transformer_encoder = nn.TransformerEncoderLayer(
                    d_model=hidden_size,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    batch_first=True
                )
            else:
                # Embedding特征经过TransformerEncoderLayer
                self.transformer_encoder = nn.TransformerEncoderLayer(
                    d_model=hidden_size,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    batch_first=True
                )

            # 融合模块：融合编码后的特征和未编码的特征
            self.fusion_module = EarlyEmbeddingFusion(
                feature_dim=hidden_size,
                embedding_dim=hidden_size,
                fusion_dim=hidden_size,
                fusion_method=fusion_method,
                attention_heads=attention_heads,
                attention_dropout=attention_dropout
            )
        else:
            # 不使用embedding融合时，只处理原始特征
            self.feature_projection = nn.Sequential(
                nn.Linear(input_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout)
            )

            # 原始特征的TransformerEncoderLayer
            self.transformer_encoder = nn.TransformerEncoderLayer(
                d_model=hidden_size,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                batch_first=True
            )

        # LSTM层：接收融合后的特征
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )

        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),  # *2 因为双向LSTM
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.LayerNorm(hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout // 2),
            nn.Linear(hidden_size // 2, output_size)
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LSTM):
                for name, param in module.named_parameters():
                    if 'weight' in name:
                        nn.init.xavier_uniform_(param)
                    elif 'bias' in name:
                        nn.init.zeros_(param)

    def forward(self, x, embedding_features=None):
        batch_size, seq_len, _ = x.shape

        if self.use_embedding_fusion and embedding_features is not None:
            # 分离非embedding特征和embedding特征
            non_embedding_features = x[:, :, :self.non_embedding_size]  # [batch_size, seq_len, non_embedding_size]

            # 投影到hidden_size
            feature_proj = self.feature_projection(non_embedding_features)  # [batch_size, seq_len, hidden_size]
            embedding_proj = self.embedding_projection(embedding_features)  # [batch_size, seq_len, hidden_size]

            # 根据encode_feature决定哪个特征经过TransformerEncoderLayer
            if self.encode_feature:
                # 原始特征经过TransformerEncoderLayer
                feature_encoded = self.transformer_encoder(feature_proj)  # [batch_size, seq_len, hidden_size]
                # Embedding特征不经过编码器，直接使用
                embedding_encoded = embedding_proj  # [batch_size, seq_len, hidden_size]
            else:
                # Embedding特征经过TransformerEncoderLayer
                embedding_encoded = self.transformer_encoder(embedding_proj)  # [batch_size, seq_len, hidden_size]
                # 原始特征不经过编码器，直接使用
                feature_encoded = feature_proj  # [batch_size, seq_len, hidden_size]

            # 融合编码后的特征和未编码的特征
            fused_features = self.fusion_module(feature_encoded,
                                                embedding_encoded)  # [batch_size, seq_len, hidden_size]
        else:
            # 不使用embedding融合时，只处理原始特征
            feature_proj = self.feature_projection(x)  # [batch_size, seq_len, hidden_size]
            fused_features = self.transformer_encoder(feature_proj)  # [batch_size, seq_len, hidden_size]

        # LSTM处理：接收融合后的特征
        lstm_out, (h_n, c_n) = self.lstm(fused_features)  # [batch_size, seq_len, hidden_size * 2]

        # 取最后一个时间步的输出
        last_output = lstm_out[:, -1, :]  # [batch_size, hidden_size * 2]

        # 分类
        output = self.classifier(last_output)  # [batch_size, output_size]

        # 为了兼容性，返回一个额外的输出
        out1 = torch.zeros(batch_size, 25).to(x.device)  # 创建一个占位符输出

        return output, out1


# ====================== CCL Model 组件 ======================
class UnimodalFeatureExtractor(nn.Module):
    """
    提取单模态特征 Fg 和 Fp
    对应论文中的 SNN 层 + 聚合层
    保持三维结构 [B, T, D]，不进行池化
    """

    def __init__(self, input_dim, output_dim=256, use_temporal_encoder=True):
        super().__init__()
        self.output_dim = output_dim
        # 简单的按时间步线性投影：将输入维度映射到输出维度
        self.proj = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        # x: [B, T, input_dim] -> 简单线性映射到 [B, T, output_dim]
        B, T, _ = x.shape
        x_flat = x.reshape(-1, x.shape[-1])  # [B*T, input_dim]
        y_flat = self.proj(x_flat)  # [B*T, output_dim]
        y = y_flat.reshape(B, T, self.output_dim)  # [B, T, output_dim]
        return y


class Attention(nn.Module):
    """
    协同注意力模块
    """

    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads

        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class CoAttentionBlock(nn.Module):
    """
    协同注意力块，用于桥接跨模态交互
    """

    def __init__(self, dim, num_heads=8, mlp_ratio=4.0, qkv_bias=False, qk_scale=None,
                 drop=0., attn_drop=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias,
                              qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            act_layer(),
            nn.Dropout(drop),
            nn.Linear(mlp_hidden_dim, dim),
            nn.Dropout(drop)
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class CrossAttention(nn.Module):
    """
    交互注意力模块：实现两个模态之间的交叉注意力
    """

    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.k = nn.Linear(dim, dim, bias=qkv_bias)
        self.v = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, query, key, value):
        """
        query: [B, T, dim] - 查询模态
        key: [B, T, dim] - 键模态
        value: [B, T, dim] - 值模态
        返回: [B, T, dim]
        """
        B, N, C = query.shape
        _, M, _ = key.shape

        q = self.q(query).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1,
                                                                                     3)  # [B, num_heads, N, head_dim]
        k = self.k(key).reshape(B, M, self.num_heads, C // self.num_heads).permute(0, 2, 1,
                                                                                   3)  # [B, num_heads, M, head_dim]
        v = self.v(value).reshape(B, M, self.num_heads, C // self.num_heads).permute(0, 2, 1,
                                                                                     3)  # [B, num_heads, M, head_dim]

        attn = (q @ k.transpose(-2, -1)) * self.scale  # [B, num_heads, N, M]
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)  # [B, N, C]
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class CrossAttentionBlock(nn.Module):
    """
    交互注意力块：实现双向交互注意力
    """

    def __init__(self, dim, num_heads=8, mlp_ratio=4.0, qkv_bias=False, qk_scale=None,
                 drop=0., attn_drop=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1_query = norm_layer(dim)
        self.norm1_key = norm_layer(dim)
        self.cross_attn = CrossAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias,
                                         qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            act_layer(),
            nn.Dropout(drop),
            nn.Linear(mlp_hidden_dim, dim),
            nn.Dropout(drop)
        )

    def forward(self, x1, x2):
        """
        x1: [B, T, dim] - 第一个模态
        x2: [B, T, dim] - 第二个模态
        返回: (x1_out, x2_out) - 交互后的两个模态
        """
        # 双向交互注意力
        # x1 作为 query，x2 作为 key 和 value
        x1_out = x1 + self.cross_attn(self.norm1_query(x1), self.norm1_key(x2), self.norm1_key(x2))
        # x2 作为 query，x1 作为 key 和 value
        x2_out = x2 + self.cross_attn(self.norm1_query(x2), self.norm1_key(x1), self.norm1_key(x1))

        # MLP
        x1_out = x1_out + self.mlp(self.norm2(x1_out))
        x2_out = x2_out + self.mlp(self.norm2(x2_out))

        return x1_out, x2_out


def MLP_Block(dim1, dim2, dropout=0.15):
    """MLP块：用于特征对齐"""
    return nn.Sequential(
        nn.Linear(dim1, dim2),
        nn.LayerNorm(dim2),
        nn.ReLU(),
        nn.Dropout(dropout)
    )


class Interaction_Estimator(nn.Module):
    """
    交互估计器：通过特征对齐和注意力机制计算两个模态之间的交互知识
    用于提取公共知识C和协同知识S
    """

    def __init__(self, feat_dim=256, dropout=0.1):
        super().__init__()
        self.feat_dim = feat_dim

        # 特征对齐层
        self.geno_fc = MLP_Block(feat_dim, feat_dim, dropout=dropout)
        self.path_fc = MLP_Block(feat_dim, feat_dim, dropout=dropout)

        # 注意力权重计算层
        self.geno_atten = nn.Linear(feat_dim, 1)
        self.path_atten = nn.Linear(feat_dim, 1)

    def forward(self, gfeat, pfeat):
        """
        gfeat: [B, T, feat_dim] - 原始特征（基因组/非embedding特征）
        pfeat: [B, T, feat_dim] - embedding特征（病理/embedding特征）
        返回: [B, T, feat_dim] - 交互知识
        """
        B, T, D = gfeat.shape

        # 步骤1: 特征对齐
        g_align = self.geno_fc(gfeat)  # [B, T, feat_dim]
        p_align = self.path_fc(pfeat)  # [B, T, feat_dim]

        # 步骤2: 计算所有特征对之间的交互矩阵
        # g_align: [B, T, D] -> [B, T, 1, D]
        # p_align: [B, T, D] -> [B, 1, T, D]
        # atten: [B, T, T, D] - 所有时间步对之间的交互
        atten = g_align.unsqueeze(2) * p_align.unsqueeze(1)  # [B, T, T, D]

        # 步骤3: 计算注意力权重
        # 基因组对病理的注意力：对每个g_align时间步，计算对所有p_align时间步的注意力
        geno_att = torch.sigmoid(self.geno_atten(atten)).squeeze(-1)  # [B, T, T]
        # 病理对基因组的注意力：转置后计算
        path_att = torch.sigmoid(self.path_atten(atten.permute(0, 2, 1, 3))).squeeze(-1)  # [B, T, T]

        # 步骤4: 加权融合得到交互知识
        # 对p_align的每个时间步，使用path_att加权聚合所有时间步的信息
        # p_align: [B, T, D], path_att: [B, T, T]
        # 使用einsum进行加权求和：对每个目标时间步t，加权所有源时间步的信息
        p_weighted = torch.einsum('btd,bkt->bkd', p_align, path_att)  # [B, T, D]
        # 对g_align的每个时间步，使用geno_att加权聚合所有时间步的信息
        g_weighted = torch.einsum('btd,bkt->bkd', g_align, geno_att)  # [B, T, D]

        # 融合两个加权特征
        interaction = p_weighted + g_weighted  # [B, T, D]

        return interaction


class MKDDecomposition(nn.Module):
    """
    MKD分解模块：提取P（原始特征独特知识）、G（embedding特征独特知识）、
    C（公共知识）、S（协同知识）
    使用Interaction_Estimator方法计算C和S
    支持消融实验：可以通过参数控制各组件的启用/禁用
    """

    def __init__(self, feature_dim=256, num_heads=8, mlp_ratio=4.0, drop=0.1,
                 common_dropout=None, synergy_dropout=None,
                 use_component_P=True, use_component_G=True,
                 use_component_C=True, use_component_S=True):
        super().__init__()
        self.feature_dim = feature_dim
        self.use_component_P = use_component_P
        self.use_component_G = use_component_G
        self.use_component_C = use_component_C
        self.use_component_S = use_component_S

        # 设置不同的dropout参数，如果未指定则使用默认值
        if common_dropout is None:
            common_dropout = drop
        if synergy_dropout is None:
            synergy_dropout = drop * 1.5  # 协同编码器使用更大的dropout以增强泛化

        # 两个独立的模态编码器：分别提取独特知识P和G
        if use_component_P:
            self.modal_encoder_P = nn.Sequential(
                nn.Linear(feature_dim, feature_dim * 2),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(feature_dim * 2, feature_dim),
                nn.Dropout(drop)
            )
        else:
            self.modal_encoder_P = None

        if use_component_G:
            self.modal_encoder_G = nn.Sequential(
                nn.Linear(feature_dim, feature_dim * 2),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(feature_dim * 2, feature_dim),
                nn.Dropout(drop)
            )
        else:
            self.modal_encoder_G = None

        # 公共编码器：使用Interaction_Estimator提取公共知识C
        # 使用较小的dropout，专注于提取稳定的公共知识
        if use_component_C:
            self.common_encoder = Interaction_Estimator(feat_dim=feature_dim, dropout=common_dropout)
        else:
            self.common_encoder = None

        # 协同编码器：使用Interaction_Estimator提取协同知识S
        # 使用不同的dropout参数，学习更复杂的协同增强模式
        if use_component_S:
            self.synergy_encoder = Interaction_Estimator(feat_dim=feature_dim, dropout=synergy_dropout)
        else:
            self.synergy_encoder = None

    def forward(self, Fg, Fp):
        """
        Fg: [B, T, feature_dim] - 原始特征表示
        Fp: [B, T, feature_dim] - embedding特征表示
        返回: P, G, C, S (均为 [B, T, feature_dim]，如果组件未启用则返回零张量)
        """
        # 提取独特知识：使用两个独立的编码器
        if self.use_component_P:
            P = self.modal_encoder_P(Fg)  # [B, T, feature_dim] - 原始特征独特知识
        else:
            P = torch.zeros_like(Fg)  # 如果未启用，返回零张量

        if self.use_component_G:
            G = self.modal_encoder_G(Fp)  # [B, T, feature_dim] - embedding特征独特知识
        else:
            G = torch.zeros_like(Fp)  # 如果未启用，返回零张量

        # 公共编码器：使用Interaction_Estimator提取公共知识C
        # 通过特征对齐和注意力机制计算两个模态的公共交互知识
        if self.use_component_C:
            C = self.common_encoder(Fg, Fp)  # [B, T, feature_dim]
        else:
            C = torch.zeros_like(Fg)  # 如果未启用，返回零张量

        # 协同编码器：使用Interaction_Estimator提取协同知识S
        # 通过不同的参数学习协同增强的交互知识
        if self.use_component_S:
            S = self.synergy_encoder(Fg, Fp)  # [B, T, feature_dim]
        else:
            S = torch.zeros_like(Fg)  # 如果未启用，返回零张量

        return P, G, C, S


class CCLModel(nn.Module):
    """
    CCL模型：Cohort Contrastive Learning Model
    """

    def __init__(self, non_embedding_size, embedding_dim=64, feature_dim=256,
                 num_heads=8, num_transformer_layers=2, output_size=2,
                 use_embedding_fusion=True, alpha=1.0):
        super().__init__()
        self.use_embedding_fusion = use_embedding_fusion
        self.feature_dim = feature_dim
        self.alpha = alpha  # Lk损失的权重（总损失 = Lself + alpha * Lk）
        self.non_embedding_size = non_embedding_size  # 保存以便forward使用

        # 单模态特征提取器
        self.feature_extractor = UnimodalFeatureExtractor(
            input_dim=non_embedding_size,
            output_dim=feature_dim,
            use_temporal_encoder=True
        )

        self.embedding_extractor = UnimodalFeatureExtractor(
            input_dim=embedding_dim,
            output_dim=feature_dim,
            use_temporal_encoder=True
        )

        # MKD分解模块
        self.mkd_decomposition = MKDDecomposition(
            feature_dim=feature_dim,
            num_heads=num_heads
        )

        # 将四个知识组件拼接后的高维特征压缩回 feature_dim，便于后续Transformer/LSTM处理
        self.decomposition_projection = nn.Sequential(
            nn.Linear(feature_dim * 4, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )

        # Transformer编码器：处理拼接后的P, G, C, S
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=num_heads,
            dim_feedforward=feature_dim * 4,
            dropout=0.1,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_transformer_layers)

        # LSTM层：用于进一步处理transformer编码后的特征
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=feature_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1 if num_transformer_layers > 1 else 0,
            bidirectional=False
        )

        # 分类头：简单的线性层
        self.classifier = nn.Linear(feature_dim, output_size)

    def forward(self, x, embedding_features=None):
        """
        x: [B, T, input_size] - 输入序列
        embedding_features: [B, T, embedding_dim] - embedding序列
        返回: (output, out1, decomposition_features)
        decomposition_features包含: Fg, Fp, P, G, C, S 用于计算损失
        """
        batch_size = x.size(0)

        if self.use_embedding_fusion and embedding_features is not None:
            # 分离非embedding特征（根据实际数据，前non_embedding_size个是原始特征）
            # 这里需要根据实际输入维度计算
            non_embedding_features = x[:, :, :self.non_embedding_size]

            # 提取单模态特征（保持三维结构）
            Fg_3d = self.feature_extractor(non_embedding_features)  # [B, T, feature_dim]
            Fp_3d = self.embedding_extractor(embedding_features)  # [B, T, feature_dim]
        else:
            # 如果不使用embedding，只提取原始特征
            Fg_3d = self.feature_extractor(x)  # [B, T, feature_dim]
            Fp_3d = torch.zeros_like(Fg_3d)  # 占位符，保持三维

        # MKD分解（使用三维输入）
        P_3d, G_3d, C_3d, S_3d = self.mkd_decomposition(Fg_3d, Fp_3d)  # 每个都是 [B, T, feature_dim]

        # 拼接四个分解后的信息
        # 将P, G, C, S在特征维度拼接，得到 [B, T, 4*feature_dim]
        decomposed_features = torch.cat([P_3d, G_3d, C_3d, S_3d], dim=2)  # [B, T, 4*feature_dim]

        # 投影回 feature_dim，保持后续模块的输入维度一致
        decomposed_features = self.decomposition_projection(decomposed_features)  # [B, T, feature_dim]

        # Transformer编码
        encoded = self.transformer_encoder(decomposed_features)  # [B, T, feature_dim]

        # LSTM处理
        lstm_out, (h_n, c_n) = self.lstm(encoded)  # lstm_out: [B, T, feature_dim]

        # 池化（取最后一个时间步）
        pooled = lstm_out[:, -1, :]  # [B, feature_dim] - 取最后一个时间步
        # 或者使用平均池化：pooled = lstm_out.mean(dim=1)  # [B, feature_dim]

        # 分类
        output = self.classifier(pooled)  # [B, output_size]

        # 为了兼容性，返回一个额外的输出
        out1 = torch.zeros(batch_size, 25).to(x.device)

        # 返回分解特征用于损失计算（保持三维格式）
        decomposition_features = {
            'Fg': Fg_3d,  # [B, T, feature_dim]
            'Fp': Fp_3d,  # [B, T, feature_dim]
            'P': P_3d,  # [B, T, feature_dim]
            'G': G_3d,  # [B, T, feature_dim]
            'C': C_3d,  # [B, T, feature_dim]
            'S': S_3d  # [B, T, feature_dim]
        }

        return output, out1, decomposition_features


def compute_lk_loss(decomposition_features, use_component_P=True, use_component_G=True,
                   use_component_C=True, use_component_S=True):
    """
    计算Lk损失（使用Mask机制，参考论文代码）

    使用Mask机制明确约束各个知识组件与原始特征的相似性关系：
    - C (公共知识/common): 应该与 Fg 和 Fp 都相似 [1, 1]
    - S (协同知识/synergy): 不应该与 Fg 和 Fp 相似 [0, 0]
    - P (原始特征独特知识/g_spec): 应该与 Fg 相似，不应该与 Fp 相似 [1, 0]
    - G (embedding特征独特知识/p_spec): 不应该与 Fg 相似，应该与 Fp 相似 [0, 1]

    损失公式：intra_loss = mean(|sim| * (1 - mask) - mask * sim) + 1
    - mask=1的位置（应该相似）：损失 = -sim（鼓励相似度大）
    - mask=0的位置（不应该相似）：损失 = |sim|（鼓励相似度接近0）

    支持三维输入：[B, T, feature_dim]
    支持消融实验：只计算启用组件的损失
    """
    Fg = decomposition_features['Fg']  # [B, T, feature_dim] - 原始特征 (gene)
    Fp = decomposition_features['Fp']  # [B, T, feature_dim] - embedding特征 (path)
    
    device = Fg.device
    batch_size = Fg.size(0)

    # 组织知识组件和对应的mask，只包含启用的组件
    # 顺序：[C, S, P, G] 对应 mask: [[1,1], [0,0], [1,0], [0,1]]
    indiv = []
    mask_rows = []
    
    if use_component_C:
        C = decomposition_features['C']  # [B, T, feature_dim] - 公共知识 (common)
        indiv.append(C)
        mask_rows.append([1, 1])  # common 应该与 gene 和 path 都相似
    
    if use_component_S:
        S = decomposition_features['S']  # [B, T, feature_dim] - 协同知识 (synergy)
        indiv.append(S)
        mask_rows.append([0, 0])  # synergy 不应该与 gene 和 path 相似
    
    if use_component_P:
        P = decomposition_features['P']  # [B, T, feature_dim] - 原始特征独特知识 (g_spec)
        indiv.append(P)
        mask_rows.append([1, 0])  # g_spec 应该与 gene 相似，不应该与 path 相似
    
    if use_component_G:
        G = decomposition_features['G']  # [B, T, feature_dim] - embedding特征独特知识 (p_spec)
        indiv.append(G)
        mask_rows.append([0, 1])  # p_spec 不应该与 gene 相似，应该与 path 相似

    # 如果没有启用的组件，返回零损失
    if len(indiv) == 0:
        return torch.tensor(0.0, device=device)

    # 组织原始特征：[gene, path]
    # 对应：[Fg, Fp]
    origs = [Fg, Fp]  # 2个原始特征，每个都是 [B, T, feature_dim]

    # 定义Mask：[num_components, 2]
    mask = torch.tensor(mask_rows, dtype=torch.float32, device=device)  # [num_components, 2]

    # 计算每个知识组件与每个原始特征的余弦相似度
    # 对于三维输入 [B, T, D]，我们需要在时间维度上计算相似度
    # 使用向量化方式计算所有相似度：[B, 4, 2]
    sim_list = []

    for indiv_feat in indiv:  # 遍历4个知识组件
        sim_row = []
        for orig_feat in origs:  # 遍历2个原始特征
            # 计算余弦相似度：[B, T, D] -> [B, T] -> [B]
            # 在特征维度(dim=2)上归一化，然后在时间维度(dim=1)上取平均
            indiv_norm = F.normalize(indiv_feat, p=2, dim=2)  # [B, T, D]
            orig_norm = F.normalize(orig_feat, p=2, dim=2)  # [B, T, D]
            sim = (indiv_norm * orig_norm).sum(dim=2)  # [B, T]
            sim_mean = sim.mean(dim=1)  # [B] - 在时间维度上取平均
            sim_row.append(sim_mean)

        # sim_row: 2个元素的列表，每个元素是 [B]
        sim_list.append(torch.stack(sim_row, dim=1))  # [B, 2]

    # 将所有行堆叠：[B, num_components, 2]
    num_components = len(indiv)
    sim = torch.stack(sim_list, dim=1)  # [B, num_components, 2]

    # 扩展mask以匹配batch维度：[num_components, 2] -> [1, num_components, 2] -> [B, num_components, 2]
    mask_expanded = mask.unsqueeze(0).expand(batch_size, -1, -1)  # [B, num_components, 2]

    # 计算损失：intra_loss = mean(|sim| * (1 - mask) - mask * sim) + 1
    # 对于mask=1的位置：损失项 = -sim（鼓励相似度大，即sim接近1）
    # 对于mask=0的位置：损失项 = |sim|（鼓励相似度接近0）
    abs_sim = torch.abs(sim)  # [B, num_components, 2]
    loss_terms = abs_sim * (1 - mask_expanded) - mask_expanded * sim  # [B, num_components, 2]

    # 对所有位置取平均，然后加上常数项（与原论文代码一致，保持非负，避免对总损失产生不合理的负向拉动）
    intra_loss = loss_terms.mean() + 1.0

    return intra_loss


# 计算类别权重
labels_array = np.array(labels)
class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(labels_array), y=labels_array)
class_weights = torch.tensor(class_weights, dtype=torch.float).to(DEVICE)


# 自定义损失函数
class ThresholdSensitiveLoss(nn.Module):
    def __init__(self, class_weights, threshold=0.5, lambda_=1.0, gamma=2.0, reduction='mean'):
        super(ThresholdSensitiveLoss, self).__init__()
        self.class_weights = class_weights
        self.threshold = threshold
        self.lambda_ = lambda_
        self.gamma = gamma
        self.reduction = reduction
        self.ce_loss = nn.CrossEntropyLoss(weight=self.class_weights, reduction='none')

    def forward(self, inputs, targets):
        # 计算标准的交叉熵损失
        ce_loss = self.ce_loss(inputs, targets)

        # 获取每个样本属于 Class 1 的概率
        probs = torch.softmax(inputs, dim=1)[:, 1]

        # 计算与阈值的距离
        distance_from_threshold = torch.abs(probs - self.threshold)

        # 计算阈值敏感的惩罚项
        threshold_penalty = self.lambda_ * (1 - distance_from_threshold) ** self.gamma

        # 总损失 = 交叉熵损失 + 阈值敏感的惩罚项
        total_loss = ce_loss + threshold_penalty

        if self.reduction == 'mean':
            return torch.mean(total_loss)
        elif self.reduction == 'sum':
            return torch.sum(total_loss)
        else:
            return total_loss


import torch
import torch.nn as nn
import torch.optim as optim


# 定义优化器时加入权重衰减


class SmoothL1Loss(nn.Module):
    def __init__(self):
        super(SmoothL1Loss, self).__init__()

    def forward(self, input, target):
        diff = input - target
        abs_diff = torch.abs(diff)
        loss = torch.where(abs_diff < 1, 0.5 * diff ** 2, abs_diff - 0.5)
        return loss.mean()


class RegressionLoss(nn.Module):
    def __init__(self, weight_decay=1e-4):
        super(RegressionLoss, self).__init__()
        self.mse_loss = nn.MSELoss()
        self.smooth_l1_loss = SmoothL1Loss()
        self.weight_decay = weight_decay

    def forward(self, out1, seq):
        mse = self.mse_loss(out1, seq)
        smooth_l1 = self.smooth_l1_loss(out1, seq)
        return mse + smooth_l1 + self.weight_decay * (out1 ** 2).mean()


regressionLoss = RegressionLoss()

# 初始化损失函数：阈值敏感损失和带类别权重的基线交叉熵
baseline_ce = nn.CrossEntropyLoss(weight=class_weights)

if LOSS_TYPE == 'threshold':
    criterion = ThresholdSensitiveLoss(
        class_weights=class_weights,
        threshold=LOSS_THRESHOLD,
        lambda_=LAMBDA_PARAM,
        gamma=GAMMA_PARAM
    ).to(DEVICE)
else:
    criterion = baseline_ce.to(DEVICE)


# 训练单个模型
def train_model(model, dataloader, criterion, optimizer, epochs, patience=PATIENCE, threshold=0.5, model_idx=1):
    logger.log(f"🚀 开始训练模型 {model_idx}")
    logger.log(f"   📊 模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
    logger.log(f"   🔧 可训练参数数量: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    model.train()
    best_loss = float('inf')
    patience_counter = 0
    best_model_state_dict = None
    start_time = time.time()

    for epoch in range(epochs):
        epoch_start_time = time.time()
        all_probs = []
        all_targets = []
        running_loss = 0.0
        batch_count = 0

        for batch_idx, batch in enumerate(dataloader):
            if len(batch) == 4:  # 包含embedding数据
                inputs, targets, _, embedding_features = batch
                inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
                embedding_features = embedding_features.to(DEVICE)
            else:  # 不包含embedding数据
                inputs, targets, _ = batch
                inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
                embedding_features = None

            # 根据是否使用embedding融合选择输入特征
            if USE_EMBEDDING_FUSION and embedding_features is not None:
                # 使用embedding融合时，输入所有特征
                model_inputs = inputs
            else:
                # 不使用embedding融合时，只使用最后25个特征
                model_inputs = inputs[:, :, -25:]

            optimizer.zero_grad()

            # 前向传播
            model_outputs = model(model_inputs, embedding_features)

            # 检查是否返回了decomposition_features（CCLModel或使用CCL_FUSION的模型）
            if len(model_outputs) == 3:
                # 返回了decomposition_features，使用组合损失函数
                outputs, out1, decomposition_features = model_outputs
                # Lself损失（分类损失）
                lself = criterion(outputs, targets)
                # Lk损失（知识分解损失）
                # 从模型属性中获取组件启用参数
                use_P = getattr(model, 'use_component_P', USE_CCL_COMPONENT_P)
                use_G = getattr(model, 'use_component_G', USE_CCL_COMPONENT_G)
                use_C = getattr(model, 'use_component_C', USE_CCL_COMPONENT_C)
                use_S = getattr(model, 'use_component_S', USE_CCL_COMPONENT_S)
                lk = compute_lk_loss(decomposition_features, 
                                     use_component_P=use_P, use_component_G=use_G,
                                     use_component_C=use_C, use_component_S=use_S)
                # 获取alpha值（从模型属性中获取）
                alpha = getattr(model, 'alpha', CCL_FUSION_ALPHA)
                # 总损失 = Lself + alpha * Lk
                # 这样分类损失占主导，Lk损失作为正则化项
                # 添加调试信息（可选，用于监控损失比例）
                if batch_idx == 0 and epoch % 10 == 0:
                    logger.log(
                        f"   🔍 Epoch {epoch}: Lself={lself.item():.4f}, Lk={lk.item():.4f}, alpha*Lk={alpha * lk.item():.4f}")
                # alpha热身：前10个epoch线性从0到alpha，避免前期被Lk主导
                alpha_warmup = alpha * min(1.0, (epoch + 1) / 10.0)
                loss = lself + alpha_warmup * lk
            else:
                # 普通模型，只使用分类损失
                outputs, out1 = model_outputs
                classification_loss = criterion(outputs, targets)
                # regression_loss = regressionLoss(out1, seq1)*0.000000005
                loss = classification_loss  # + regression_loss

            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            batch_count += 1

            # 获取每个样本属于 Class 1 的概率
            probs = torch.softmax(outputs, dim=1)[:, 1].cpu().detach().numpy()
            all_probs.extend(probs)
            all_targets.extend(targets.cpu().numpy())

        epoch_loss = running_loss / len(dataloader)
        epoch_time = time.time() - epoch_start_time
        all_probs = np.array(all_probs)
        all_targets = np.array(all_targets)

        # 根据给定的阈值进行分类
        preds = (all_probs >= threshold).astype(int)

        # 计算并打印训练正确率
        train_accuracy = accuracy_score(all_targets, preds)
        conf_matrix = confusion_matrix(all_targets, preds, labels=[0, 1])
        class_accuracy = conf_matrix.diagonal() / conf_matrix.sum(axis=1)

        # 使用logger记录训练结果
        logger.log_training_result(model_idx, epoch, epoch_loss, train_accuracy, class_accuracy, epoch_time)

        # 早停机制
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            patience_counter = 0
            best_model_state_dict = model.state_dict()
            logger.log(f"   💾 保存最佳模型 (Loss: {best_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                total_time = time.time() - start_time
                logger.log(f"   ⏹️  早停触发 (Epoch {epoch + 1}, 总耗时: {total_time:.1f}s)")
                break

    total_time = time.time() - start_time
    logger.log(f"✅ 模型 {model_idx} 训练完成，总耗时: {total_time:.1f}s")
    logger.log_separator()

    # 返回最佳模型的状态字典
    return best_model_state_dict


# 测试单个模型
def test_model(model, dataloader, threshold=0.5):
    model.eval()
    all_probs = []
    all_targets = []

    with torch.no_grad():
        for batch in dataloader:
            if len(batch) == 4:  # 包含embedding数据
                inputs, targets, _, embedding_features = batch
                inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
                embedding_features = embedding_features.to(DEVICE)
            else:  # 不包含embedding数据
                inputs, targets, _ = batch
                inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
                embedding_features = None

            # 根据是否使用embedding融合选择输入特征
            if USE_EMBEDDING_FUSION and embedding_features is not None:
                # 使用embedding融合时，输入所有特征
                model_inputs = inputs
            else:
                # 不使用embedding融合时，只使用最后25个特征
                model_inputs = inputs[:, :, -25:]

            # 前向传播
            model_outputs = model(model_inputs, embedding_features)

            # 检查是否返回了decomposition_features
            if len(model_outputs) == 3:
                outputs, _, _ = model_outputs
            else:
                outputs, _ = model_outputs

            # 获取每个样本属于 Class 1 的概率
            probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
            all_probs.extend(probs)
            all_targets.extend(targets.cpu().numpy())

    all_probs = np.array(all_probs)
    all_targets = np.array(all_targets)

    # 根据给定的阈值进行分类
    preds = (all_probs >= threshold).astype(int)

    # 计算并打印测试正确率
    test_accuracy = accuracy_score(all_targets, preds)
    print(f'Test Accuracy: {test_accuracy:.4f}')

    # 打印分类报告
    print("Classification Report:")
    print(classification_report(all_targets, preds))

    # 打印混淆矩阵
    print("Confusion Matrix:")
    print(confusion_matrix(all_targets, preds, labels=[0, 1]))

    # 计算 ROC 曲线和 AUC
    fpr, tpr, _ = roc_curve(all_targets, all_probs)
    roc_auc = auc(fpr, tpr)
    print(f"AUC: {roc_auc:.4f}")

    # 绘制 ROC 曲线
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.show()


# 训练多个模型并保存最佳状态
logger.log("🤖 模型训练阶段:")
logger.log_separator()

models = []
best_model_states = []
total_training_start = time.time()

for i, train_loader in enumerate(train_dataloaders):
    current_ratio = target_ratios[i]
    logger.log(f"🔧 初始化并训练模型 {i + 1}/{NUM_MODELS} (Target Ratio: {current_ratio})")

    # 根据是否使用embedding融合设置正确的输入维度
    if USE_EMBEDDING_FUSION:
        model_input_size = sequences.shape[2]
    else:
        model_input_size = 25

        # 根据是否使用embedding融合设置正确的输入维度
    if USE_EMBEDDING_FUSION:
        # 使用embedding融合时，输入维度是所有特征的总数
        model_input_size = sequences.shape[2]  # 使用实际的特征数量
        logger.log(f"   🔗 使用embedding融合，模型输入维度: {model_input_size}")
    else:
        # 不使用embedding融合时，只使用最后25个特征
        model_input_size = 25
        logger.log(f"   📊 不使用embedding融合，模型输入维度: {model_input_size}")

    # 根据配置选择模型类型
    if USE_MODEL == "Informer":
        logger.log(f"   🤖 使用融合embedding的Informer模型，融合方式: {FUSION_METHOD}")
        logger.log(
            f"   📊 Informer参数: d_model={D_MODEL}, n_heads={N_HEADS}, e_layers={E_LAYERS}, d_layers={D_LAYERS}, d_ff={D_FF}")
        model = EmbeddingFusionInformer(
            input_size=model_input_size,
            embedding_dim=64,
            d_model=D_MODEL,
            n_heads=N_HEADS,
            e_layers=E_LAYERS,
            d_layers=D_LAYERS,
            d_ff=D_FF,
            dropout=INFORMER_DROPOUT,
            attn=ATTN_TYPE,
            embed='fixed',
            freq='h',
            activation=ACTIVATION,
            output_attention=False,
            distil=True,
            mix=True,
            fusion_method=FUSION_METHOD,
            use_embedding_fusion=USE_EMBEDDING_FUSION,
            output_size=2,
            attention_heads=ATTENTION_HEADS,
            attention_dropout=ATTENTION_DROPOUT
        ).to(DEVICE)
    elif USE_MODEL == "InformerLSTM":
        logger.log(f"   🤖 使用Informer-LSTM模型，融合方式: {FUSION_METHOD}")
        logger.log(
            f"   📊 Informer参数: d_model={D_MODEL}, n_heads={N_HEADS}, e_layers={E_LAYERS}, d_layers={D_LAYERS}, d_ff={D_FF}")
        logger.log(f"   📊 LSTM参数: hidden_size={HIDDEN_SIZE}, num_layers={NUM_LAYERS}")
        model = InformerLSTMModel(
            input_size=model_input_size,
            embedding_dim=64,
            d_model=D_MODEL,
            n_heads=N_HEADS,
            e_layers=E_LAYERS,
            d_layers=D_LAYERS,
            d_ff=D_FF,
            dropout=INFORMER_DROPOUT,
            attn=ATTN_TYPE,
            embed='fixed',
            freq='h',
            activation=ACTIVATION,
            output_attention=False,
            distil=True,
            mix=True,
            fusion_method=FUSION_METHOD,
            use_embedding_fusion=USE_EMBEDDING_FUSION,
            output_size=2,
            attention_heads=ATTENTION_HEADS,
            attention_dropout=ATTENTION_DROPOUT,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            ccl_fusion_alpha=CCL_FUSION_ALPHA,
            use_component_P=USE_CCL_COMPONENT_P,
            use_component_G=USE_CCL_COMPONENT_G,
            use_component_C=USE_CCL_COMPONENT_C,
            use_component_S=USE_CCL_COMPONENT_S
        ).to(DEVICE)
    elif USE_MODEL == "LSTM":
        logger.log(f"   🤖 使用改进的LSTM模型，融合方式: {FUSION_METHOD}")
        model = ImprovedLSTMModel(
            input_size=model_input_size,
            hidden_size=HIDDEN_SIZE,
            num_layers=2,
            output_size=2,  # 修复为2个类别的输出
            use_embedding_fusion=USE_EMBEDDING_FUSION,
            embedding_dim=64,
            fusion_method=FUSION_METHOD,
            attention_heads=ATTENTION_HEADS,
            attention_dropout=ATTENTION_DROPOUT,
            ccl_fusion_alpha=CCL_FUSION_ALPHA,
            use_component_P=USE_CCL_COMPONENT_P,
            use_component_G=USE_CCL_COMPONENT_G,
            use_component_C=USE_CCL_COMPONENT_C,
            use_component_S=USE_CCL_COMPONENT_S
        ).to(DEVICE)
    elif USE_MODEL == "Base_LSTM":
        logger.log(f"   🤖 使用基础LSTM模型（单向LSTM），融合方式: {FUSION_METHOD}")
        model = BaseLSTMModel(
            input_size=model_input_size,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            output_size=2,
            use_embedding_fusion=USE_EMBEDDING_FUSION,
            embedding_dim=64,
            fusion_method=FUSION_METHOD,
            attention_heads=ATTENTION_HEADS,
            attention_dropout=ATTENTION_DROPOUT
        ).to(DEVICE)
    elif USE_MODEL == "Informer_Fusion_LSTM":
        logger.log(f"   🤖 使用Informer_Fusion_LSTM模型，融合方式: {FUSION_METHOD}")
        logger.log(
            f"   📊 Informer参数: d_model={D_MODEL}, n_heads={N_HEADS}, e_layers={E_LAYERS}, d_layers={D_LAYERS}, d_ff={D_FF}")
        logger.log(f"   📊 LSTM参数: hidden_size={HIDDEN_SIZE}, num_layers={NUM_LAYERS}")
        model = InformerFusionLSTMModel(
            input_size=model_input_size,
            embedding_dim=64,
            d_model=D_MODEL,
            n_heads=N_HEADS,
            e_layers=E_LAYERS,
            d_layers=D_LAYERS,
            d_ff=D_FF,
            dropout=INFORMER_DROPOUT,
            attn=ATTN_TYPE,
            embed='fixed',
            freq='h',
            activation=ACTIVATION,
            output_attention=False,
            distil=True,
            mix=True,
            fusion_method=FUSION_METHOD,
            use_embedding_fusion=USE_EMBEDDING_FUSION,
            output_size=2,
            attention_heads=ATTENTION_HEADS,
            attention_dropout=ATTENTION_DROPOUT,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS
        ).to(DEVICE)
    elif USE_MODEL == "Encoder_Fusion_LSTM":
        logger.log(f"   🤖 使用Encoder_Fusion_LSTM模型，融合方式: {FUSION_METHOD}")
        logger.log(f"   📊 TransformerEncoder参数: hidden_size={HIDDEN_SIZE}, nhead=4, dim_feedforward=128")
        logger.log(f"   📊 LSTM参数: hidden_size={HIDDEN_SIZE}, num_layers={NUM_LAYERS}")
        model = EncoderFusionLSTMModel(
            input_size=model_input_size,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            output_size=2,
            nhead=4,  # 确保hidden_size能被nhead整除
            dim_feedforward=128,
            use_embedding_fusion=USE_EMBEDDING_FUSION,
            embedding_dim=64,
            fusion_method=FUSION_METHOD,
            attention_heads=ATTENTION_HEADS,
            attention_dropout=ATTENTION_DROPOUT,
            dropout=0.1
        ).to(DEVICE)
    elif USE_MODEL == "SingleEncoder_Fusion_LSTM":
        encode_type = "原始特征" if ENCODE_FEATURE else "embedding特征"
        logger.log(f"   🤖 使用SingleEncoder_Fusion_LSTM模型，融合方式: {FUSION_METHOD}")
        logger.log(f"   📊 {encode_type}经过TransformerEncoderLayer处理")
        logger.log(f"   📊 TransformerEncoder参数: hidden_size={HIDDEN_SIZE}, nhead=4, dim_feedforward=128")
        logger.log(f"   📊 LSTM参数: hidden_size={HIDDEN_SIZE}, num_layers={NUM_LAYERS}")
        model = SingleEncoderFusionLSTMModel(
            input_size=model_input_size,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            output_size=2,
            nhead=4,  # 确保hidden_size能被nhead整除
            dim_feedforward=128,
            use_embedding_fusion=USE_EMBEDDING_FUSION,
            embedding_dim=64,
            fusion_method=FUSION_METHOD,
            attention_heads=ATTENTION_HEADS,
            attention_dropout=ATTENTION_DROPOUT,
            dropout=0.1,
            encode_feature=ENCODE_FEATURE
        ).to(DEVICE)
    elif USE_MODEL == "CCL":
        logger.log(f"   🤖 使用CCL模型（Cohort Contrastive Learning）")
        logger.log(f"   📊 CCL参数: feature_dim={CCL_FEATURE_DIM}, num_heads={CCL_NUM_HEADS}")
        logger.log(f"   📊 Transformer层数: {CCL_NUM_TRANSFORMER_LAYERS}, alpha={CCL_ALPHA}")
        # 计算non_embedding_size
        if USE_EMBEDDING_FUSION:
            non_embedding_size = model_input_size - 64
        else:
            non_embedding_size = model_input_size
        model = CCLModel(
            non_embedding_size=non_embedding_size,
            embedding_dim=64,
            feature_dim=CCL_FEATURE_DIM,
            num_heads=CCL_NUM_HEADS,
            num_transformer_layers=CCL_NUM_TRANSFORMER_LAYERS,
            output_size=2,
            use_embedding_fusion=USE_EMBEDDING_FUSION,
            alpha=CCL_ALPHA
        ).to(DEVICE)
    else:
        logger.log(f"   🤖 使用改进的TransformerLSTM模型，融合方式: {FUSION_METHOD}")
        model = TransformerLSTMModel(
            input_size=model_input_size,
            hidden_size=HIDDEN_SIZE,
            num_layers=2,
            output_size=2,  # 修复为2个类别的输出
            nhead=4,  # 修改为4，因为100能被4整除
            dim_feedforward=128,
            use_embedding_fusion=USE_EMBEDDING_FUSION,
            embedding_dim=64,
            fusion_method=FUSION_METHOD,
            attention_heads=ATTENTION_HEADS,
            attention_dropout=ATTENTION_DROPOUT
        ).to(DEVICE)
    
    # 定义优化器
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    # 训练模型 (使用当前 ratio 特定的 train_loader)
    # 注意：这里我们使用的是当前循环对应的 loader，而不是全局的 train_dataloader
    best_model_state = train_model(model, train_loader, criterion, optimizer, EPOCHS, patience=PATIENCE,
                                   threshold=TRAIN_THRESHOLD, model_idx=i + 1)
    best_model_states.append(best_model_state)
    models.append(model)

total_training_time = time.time() - total_training_start
logger.log(f"🎉 所有模型训练完成！总耗时: {total_training_time:.1f}s")
logger.log_separator()

# 加载所有模型的最佳状态
logger.log("📥 加载最佳模型状态...")
for i, model in enumerate(models):
    model.load_state_dict(best_model_states[i])
    model.eval()
    logger.log(f"   ✅ 模型 {i + 1} 最佳状态已加载")
logger.log_separator()


# 计算单个模型的灵敏度和特异度
def compute_model_metrics(model, dataloader, threshold=0.5):
    """
    计算模型在验证集上的灵敏度和特异度
    返回: (sensitivity, specificity, bacc)
    """
    model.eval()
    all_probs = []
    all_targets = []

    with torch.no_grad():
        for batch in dataloader:
            if len(batch) == 4:  # 包含embedding数据
                inputs, targets, _, embedding_features = batch
                inputs = inputs.to(DEVICE)
                embedding_features = embedding_features.to(DEVICE)
            else:  # 不包含embedding数据
                inputs, targets, _ = batch
                inputs = inputs.to(DEVICE)
                embedding_features = None

            # 根据是否使用embedding融合选择输入特征
            if USE_EMBEDDING_FUSION and embedding_features is not None:
                model_inputs = inputs
            else:
                model_inputs = inputs[:, :, -25:]

            # 前向传播
            model_outputs = model(model_inputs, embedding_features)

            # 检查是否返回了decomposition_features
            if len(model_outputs) == 3:
                outputs, _, _ = model_outputs
            else:
                outputs, _ = model_outputs
            probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
            all_probs.extend(probs)
            all_targets.extend(targets.cpu().numpy())

    all_probs = np.array(all_probs)
    all_targets = np.array(all_targets)

    # 根据阈值进行分类
    preds = (all_probs >= threshold).astype(int)

    # 计算混淆矩阵
    tn, fp, fn, tp = confusion_matrix(all_targets, preds, labels=[0, 1]).ravel()

    # 计算灵敏度和特异度
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # 少数类召回率
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0  # 多数类真负率

    # 计算BACC (平衡准确率)
    bacc = (sensitivity + specificity) / 2.0

    return sensitivity, specificity, bacc


# 动态加权集成测试
def ensemble_test(models, dataloader, model_metrics, threshold=0.5):
    """
    集成测试
    model_metrics: [(sensitivity, specificity, bacc), ...] 每个模型在验证集上的指标
    根据 ENSEMBLE_METHOD 选择聚合方式：dynamic / vote / weighted
    """
    logger.log(f"🧪 开始集成测试 (method={ENSEMBLE_METHOD}, 阈值: {threshold})")
    start_time = time.time()

    all_probs = []
    all_targets = []
    batch_count = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            if len(batch) == 4:  # 包含embedding数据
                inputs, targets, _, embedding_features = batch
                inputs = inputs.to(DEVICE)
                embedding_features = embedding_features.to(DEVICE)
            else:  # 不包含embedding数据
                inputs, targets, _ = batch
                inputs = inputs.to(DEVICE)
                embedding_features = None

            # 根据是否使用embedding融合选择输入特征
            if USE_EMBEDDING_FUSION and embedding_features is not None:
                model_inputs = inputs
            else:
                model_inputs = inputs[:, :, -25:]

            # 收集所有模型的预测概率
            model_probs = []
            for model in models:
                # 前向传播
                model_outputs = model(model_inputs, embedding_features)
                # 检查是否返回了decomposition_features
                if len(model_outputs) == 3:
                    outputs, _, _ = model_outputs
                else:
                    outputs, _ = model_outputs
                probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
                model_probs.append(probs)

            # 根据聚合方式进行集成
            agg_probs = []
            if ENSEMBLE_METHOD == 'dynamic':
                # 动态加权：对每个样本，根据预测概率和灵敏度/特异度计算权重
                for sample_idx in range(len(model_probs[0])):
                    sample_probs = [probs[sample_idx] for probs in model_probs]
                    weights = []
                    for prob, (sensitivity, specificity, bacc) in zip(sample_probs, model_metrics):
                        if prob > threshold:
                            weights.append(sensitivity)
                        else:
                            weights.append(1 - specificity)
                    weights = np.array(weights)
                    weights = weights / (weights.sum() + 1e-8)
                    agg_probs.append(np.sum(weights * np.array(sample_probs)))
            elif ENSEMBLE_METHOD == 'vote':
                # 投票法：多数表决，输出为投票比例（用于计算ROC/AUC）
                for sample_idx in range(len(model_probs[0])):
                    sample_probs = [probs[sample_idx] for probs in model_probs]
                    votes = [1 if p >= threshold else 0 for p in sample_probs]
                    agg_probs.append(np.mean(votes))
            else:
                # weighted：基于验证集BACC的静态加权
                global_weights = np.array([bacc for (_, _, bacc) in model_metrics])
                global_weights = global_weights / (global_weights.sum() + 1e-8)
                for sample_idx in range(len(model_probs[0])):
                    sample_probs = np.array([probs[sample_idx] for probs in model_probs])
                    agg_probs.append(np.sum(global_weights * sample_probs))

            all_probs.extend(agg_probs)
            all_targets.extend(targets.cpu().numpy())
            batch_count += 1

    test_time = time.time() - start_time
    all_probs = np.array(all_probs)
    all_targets = np.array(all_targets)

    # 根据给定的阈值进行分类
    preds = (all_probs >= threshold).astype(int)

    # 计算并打印测试正确率
    test_accuracy = accuracy_score(all_targets, preds)
    conf_matrix = confusion_matrix(all_targets, preds, labels=[0, 1])
    class_accuracy = conf_matrix.diagonal() / conf_matrix.sum(axis=1)

    # 计算 ROC 曲线和 AUC
    fpr, tpr, _ = roc_curve(all_targets, all_probs)
    roc_auc = auc(fpr, tpr)

    # 计算BACC (平衡准确率)
    tn, fp, fn, tp = conf_matrix.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    bacc = (sensitivity + specificity) / 2.0

    # 使用logger记录测试结果
    logger.log_test_result(test_accuracy, class_accuracy, roc_auc, bacc, test_time)
    logger.log(f"   📊 测试批次数: {batch_count}")

    # 记录分类报告
    logger.log("\n📋 集成分类报告:")
    logger.log(classification_report(all_targets, preds))

    # 记录混淆矩阵
    logger.log("📊 集成混淆矩阵:")
    logger.log(str(confusion_matrix(all_targets, preds)))

    # 记录ROC曲线绘制
    logger.log("📈 绘制ROC曲线...")


import pandas as pd


def save_sequences_and_targets(models, dataloader, model_metrics, threshold=0.5,
                               seq_filename="sequences_class_one.csv",
                               target_filename="targets_class_one.csv"):
    seq_class_one = []
    true_targets_class_one = []

    with torch.no_grad():
        for batch in dataloader:
            if len(batch) == 4:  # 包含embedding数据
                inputs, labels, targets, embedding_features = batch
                inputs = inputs.to(DEVICE)
                embedding_features = embedding_features.to(DEVICE)
            else:  # 不包含embedding数据
                inputs, labels, targets = batch
                inputs = inputs.to(DEVICE)
                embedding_features = None

            # 根据是否使用embedding融合选择输入特征
            if USE_EMBEDDING_FUSION and embedding_features is not None:
                model_inputs = inputs
            else:
                model_inputs = inputs[:, :, -25:]

            # 收集所有模型的预测概率
            model_probs = []
            for model in models:
                # 前向传播
                model_outputs = model(model_inputs, embedding_features)
                # 检查是否返回了decomposition_features
                if len(model_outputs) == 3:
                    outputs, _, _ = model_outputs
                else:
                    outputs, _ = model_outputs
                probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
                model_probs.append(probs)

            # 根据聚合方式进行集成
            agg_probs = []
            if ENSEMBLE_METHOD == 'dynamic':
                for sample_idx in range(len(model_probs[0])):
                    sample_probs = [probs[sample_idx] for probs in model_probs]
                    weights = []
                    for prob, (sensitivity, specificity, bacc) in zip(sample_probs, model_metrics):
                        if prob > threshold:
                            weights.append(sensitivity)
                        else:
                            weights.append(1 - specificity)
                    weights = np.array(weights)
                    weights = weights / (weights.sum() + 1e-8)
                    agg_probs.append(np.sum(weights * np.array(sample_probs)))
            elif ENSEMBLE_METHOD == 'vote':
                for sample_idx in range(len(model_probs[0])):
                    sample_probs = [probs[sample_idx] for probs in model_probs]
                    votes = [1 if p >= threshold else 0 for p in sample_probs]
                    agg_probs.append(np.mean(votes))
            else:
                global_weights = np.array([bacc for (_, _, bacc) in model_metrics])
                global_weights = global_weights / (global_weights.sum() + 1e-8)
                for sample_idx in range(len(model_probs[0])):
                    sample_probs = np.array([probs[sample_idx] for probs in model_probs])
                    agg_probs.append(np.sum(global_weights * sample_probs))

            agg_probs = np.array(agg_probs)

            # 根据给定的阈值进行分类
            preds = (agg_probs >= threshold).astype(int)
            mask = preds == 1

            if mask.any():  # 如果有满足条件的样本
                selected_inputs = inputs[mask].cpu().numpy()
                selected_targets = targets[mask].cpu().numpy()

                # 将选定的序列添加到列表中
                seq_class_one.extend(selected_inputs)
                true_targets_class_one.extend(selected_targets)

    # 检查是否收集到了任何数据点
    if not seq_class_one or not true_targets_class_one:
        print("没有找到符合条件的序列和目标。")
        return

    # 将序列数据从三维转换为二维，合并前两个维度
    seq_class_one_reshaped = np.vstack(seq_class_one)  # (total_sequences, sequence_length, num_features)
    seq_class_one_reshaped = seq_class_one_reshaped.reshape(-1, seq_class_one_reshaped.shape[
        -1])  # (total_sequences * sequence_length, num_features)

    # 创建列名
    num_features = seq_class_one_reshaped.shape[1]
    columns = [f'feature_{i}' for i in range(num_features)]

    # 创建DataFrame
    df_seq_class_one = pd.DataFrame(seq_class_one_reshaped, columns=columns)
    df_targets_class_one = pd.DataFrame(true_targets_class_one, columns=['true_target'])

    # 保存为CSV文件
    df_seq_class_one.to_csv(seq_filename, index=False)
    df_targets_class_one.to_csv(target_filename, index=False)
    print(f"Saved sequences for class one to {seq_filename}")
    print(f"Saved true targets for class one to {target_filename}")
def save_experiment_outputs(models, model_metrics, train_subset, val_subset, test_subset,
                            sequences, labels, targets, gauge_ids,
                            embedding_sequences, batch_size=BATCH_SIZE):
    """Save split indices, per-model probs, ensemble probs/preds, y_true, targets, gauge ids, and metrics.
    Data path: resultData/<model>/<fusion>/<timestamp>/
    """
    save_dir = os.path.join(RESULTS_DATA_ROOT, timestamp)
    os.makedirs(save_dir, exist_ok=True)
    file_prefix = f"{timestamp}_"

    # Save splits
    splits = {
        "train_indices": list(train_subset.indices),
        "val_indices": list(val_subset.indices),
        "test_indices": list(test_subset.indices)
    }
    with open(os.path.join(save_dir, file_prefix + "splits.json"), "w", encoding="utf-8") as f:
        json.dump(splits, f, ensure_ascii=False, indent=2)

    # Prepare dataloader for test (no shuffle to preserve order)
    test_loader = DataLoader(test_subset, batch_size=batch_size, shuffle=False)

    # Collect per-model probabilities on test set
    per_model_probs = [list() for _ in models]
    with torch.no_grad():
        for batch in test_loader:
            if len(batch) == 4:
                inputs, batch_labels, _, embedding_features = batch
                inputs = inputs.to(DEVICE)
                embedding_features = embedding_features.to(DEVICE)
            else:
                inputs, batch_labels, _ = batch
                inputs = inputs.to(DEVICE)
                embedding_features = None

            if USE_EMBEDDING_FUSION and embedding_features is not None:
                model_inputs = inputs
            else:
                model_inputs = inputs[:, :, -25:]

            for mi, model in enumerate(models):
                outputs_tuple = model(model_inputs, embedding_features)
                if len(outputs_tuple) == 3:
                    outputs, _, _ = outputs_tuple
                else:
                    outputs, _ = outputs_tuple
                probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
                per_model_probs[mi].append(probs)

    per_model_probs = [np.concatenate(chunks) if len(chunks) > 0 else np.array([])
                       for chunks in per_model_probs]

    # Ensemble probabilities using ENSEMBLE_METHOD and ENSEMBLE_THRESHOLD
    # Stack shape: [num_models, N]
    if len(per_model_probs) > 0 and per_model_probs[0].size > 0:
        model_prob_matrix = np.stack(per_model_probs, axis=0)  # [M, N]
        if ENSEMBLE_METHOD == 'dynamic':
            weights_matrix = []
            for prob_row in model_prob_matrix.T:  # iterate samples
                weights = []
                for p, (sens, spec, bacc) in zip(prob_row, model_metrics):
                    weights.append(sens if p > ENSEMBLE_THRESHOLD else (1 - spec))
                w = np.array(weights)
                w = w / (w.sum() + 1e-8)
                weights_matrix.append(w)
            weights_matrix = np.stack(weights_matrix, axis=0)  # [N, M]
            ensemble_probs = (weights_matrix * model_prob_matrix.T).sum(axis=1)
        elif ENSEMBLE_METHOD == 'vote':
            votes = (model_prob_matrix >= ENSEMBLE_THRESHOLD).astype(float)
            ensemble_probs = votes.mean(axis=0)
        else:
            global_weights = np.array([bacc for (_, _, bacc) in model_metrics])
            global_weights = global_weights / (global_weights.sum() + 1e-8)
            ensemble_probs = (global_weights[:, None] * model_prob_matrix).sum(axis=0)
    else:
        ensemble_probs = np.array([])

    # Derive preds with ENSEMBLE_THRESHOLD
    ensemble_preds = (ensemble_probs >= ENSEMBLE_THRESHOLD).astype(int) if ensemble_probs.size > 0 else np.array([])

    # Ground truth aligned with test indices
    test_indices = np.array(test_subset.indices)
    y_true = labels[test_indices]
    target_vals = targets[test_indices]
    gauge_ids_arr = gauge_ids[test_indices]

    # Save arrays
    np.save(os.path.join(save_dir, file_prefix + "y_true.npy"), y_true)
    np.save(os.path.join(save_dir, file_prefix + "targets.npy"), target_vals)
    np.save(os.path.join(save_dir, file_prefix + "gauge_ids.npy"), gauge_ids_arr)
    np.save(os.path.join(save_dir, file_prefix + "ensemble_probs.npy"), ensemble_probs)
    np.save(os.path.join(save_dir, file_prefix + "ensemble_preds.npy"), ensemble_preds)
    per_model_dir = os.path.join(save_dir, file_prefix + "per_model")
    os.makedirs(per_model_dir, exist_ok=True)
    for idx, probs in enumerate(per_model_probs):
        np.save(os.path.join(per_model_dir, f"model_{idx+1}_probs.npy"), probs)

    # Save metrics
    metrics_payload = {
        "per_model": [
            {"model_index": i + 1, "sensitivity": float(s), "specificity": float(sp), "bacc": float(b)}
            for i, (s, sp, b) in enumerate(model_metrics)
        ]
    }

    # Overall metrics on test set for ensemble
    if ensemble_probs.size > 0:
        tn, fp, fn, tp = confusion_matrix(y_true, ensemble_preds, labels=[0, 1]).ravel()
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        bacc = (sensitivity + specificity) / 2.0
        fpr, tpr, _ = roc_curve(y_true, ensemble_probs)
        auc_val = auc(fpr, tpr)
        metrics_payload["ensemble"] = {
            "accuracy": float(accuracy_score(y_true, ensemble_preds)),
            "sensitivity": float(sensitivity),
            "specificity": float(specificity),
            "bacc": float(bacc),
            "auc": float(auc_val)
        }

        # Per-site metrics (by gauge id)
        site_rows = []
        for gid in np.unique(gauge_ids_arr):
            mask = gauge_ids_arr == gid
            if mask.sum() == 0:
                continue
            y_t = y_true[mask]
            y_p = ensemble_preds[mask]
            tn2, fp2, fn2, tp2 = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()
            sens2 = tp2 / (tp2 + fn2) if (tp2 + fn2) > 0 else 0.0
            spec2 = tn2 / (tn2 + fp2) if (tn2 + fp2) > 0 else 0.0
            bacc2 = (sens2 + spec2) / 2.0
            site_rows.append({"gaugeid": int(gid), "count": int(mask.sum()),
                              "sensitivity": sens2, "specificity": spec2, "bacc": bacc2})
        pd.DataFrame(site_rows).to_csv(os.path.join(save_dir, file_prefix + "per_site_metrics.csv"), index=False)

    with open(os.path.join(save_dir, file_prefix + "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)

    # Save config snapshot
    config = {
        "use_model": USE_MODEL,
        "fusion_method": FUSION_METHOD,
        "use_embedding_fusion": USE_EMBEDDING_FUSION,
        "train_threshold": TRAIN_THRESHOLD,
        "ensemble_threshold": ENSEMBLE_THRESHOLD,
        "ensemble_method": ENSEMBLE_METHOD,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "epochs": EPOCHS,
        "hidden_size": HIDDEN_SIZE,
        "num_layers": NUM_LAYERS,
        "sequence_length": SEQUENCE_LENGTH,
        "input_size": INPUT_SIZE,
        "description": DES,
        "timestamp": timestamp
    }
    with open(os.path.join(save_dir, file_prefix + "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)


# 计算每个模型的灵敏度和特异度
logger.log("📊 计算每个模型的性能指标:")
logger.log_separator()
model_metrics = []
for i, model in enumerate(models):
    sensitivity, specificity, bacc = compute_model_metrics(model, val_dataloader, threshold=TRAIN_THRESHOLD)
    model_metrics.append((sensitivity, specificity, bacc))
    logger.log_model_metrics(i + 1, sensitivity, specificity, bacc)
logger.log_separator()

# 执行模型融合测试
logger.log("🎯 开始最终测试和结果保存:")
logger.log_separator()

# 保存可供后续分析的数据到 resultData/<model>/<fusion>/
save_experiment_outputs(
    models=models,
    model_metrics=model_metrics,
    train_subset=train_dataset,
    val_subset=val_dataset,
    test_subset=test_dataset,
    sequences=sequences,
    labels=labels,
    targets=targets,
    gauge_ids=gauge_ids,
    embedding_sequences=embedding_sequences,
    batch_size=BATCH_SIZE,
)

# 执行动态加权集成测试
ensemble_test(models, test_dataloader, model_metrics, threshold=ENSEMBLE_THRESHOLD)

# 执行模型融合测试并保存预测标签为1的sequences和它们对应的真实标签
logger.log("\n💾 保存预测结果...")
save_sequences_and_targets(models, test_dataloader, model_metrics, threshold=SAVE_THRESHOLD)

# 记录最终总结
total_end_time = time.time()
logger.log_final_summary(total_end_time)

if __name__ == "__main__":
    # 参数验证
    if USE_EMBEDDING_FUSION and not os.path.exists(DATA_FILE_WITH_EMBEDDING):
        logger.log(f"❌ 错误：embedding数据文件不存在: {DATA_FILE_WITH_EMBEDDING}")
        exit(1)

    if not USE_EMBEDDING_FUSION and not os.path.exists(DATA_FILE):
        logger.log(f"❌ 错误：数据文件不存在: {DATA_FILE}")
        exit(1)

    logger.log("✅ 参数验证通过，开始训练...")
    logger.log(f"📝 实验描述: {DES}")

    if VERBOSE:
        logger.log("🔍 详细输出模式已启用")

    # 记录结果文件路径
    logger.log(f"📁 结果将保存到: {result_filepath}")
