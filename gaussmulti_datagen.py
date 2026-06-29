import numpy as np

def gaussian_product(means, variances):
    """
    迭代相乘多个高斯分布，返回最终的均值和方差。
    Args:
        means (list of float): 高斯分布的均值列表。
        variances (list of float): 高斯分布的方差列表。

    Returns:
        final_mean (float): 最终综合的高斯分布均值。
        final_variance (float): 最终综合的高斯分布方差。
    """
    # 初始均值和方差（第一个高斯分布）
    final_mean = means[0]
    final_variance = variances[0]

    # 逐步与剩余的高斯分布相乘
    for i in range(1, len(means)):
        mean2 = means[i]
        variance2 = variances[i]

        # 高斯分布的均值和方差相乘公式
        combined_variance = 1 / (1 / final_variance + 1 / variance2)
        combined_mean = combined_variance * (final_mean / final_variance + mean2 / variance2)

        # 更新最终的均值和方差
        final_mean = combined_mean
        final_variance = combined_variance

    return final_mean, final_variance

# 生成用于深度学习训练的数据集
def generate_dataset(num_samples, num_gaussians):
    """
    生成高斯分布参数和迭代相乘结果的数据集。

    Args:
        num_samples (int): 数据集样本数量。
        num_gaussians (int): 每个样本中高斯分布的数量。

    Returns:
        inputs (ndarray): 输入数据（均值和方差）。
        outputs (ndarray): 输出数据（最终综合的均值和方差）。
    """
    inputs = []
    outputs = []
    for _ in range(num_samples):
        means = np.random.uniform(-1, 1, num_gaussians)
        variances = np.random.uniform(0, 0.5, num_gaussians)
        final_mean, final_variance = gaussian_product(means, variances)
        inputs.append(np.concatenate([means, variances]))
        outputs.append([final_mean, final_variance])
    return np.array(inputs), np.array(outputs)

# 生成2000个样本，每个样本包含6组高斯分布
num_samples = 20000
num_gaussians = 10
inputs, outputs = generate_dataset(num_samples, num_gaussians)

# 保存数据集到文件
np.savez("gaussian_dataset.npz", inputs=inputs, outputs=outputs)
print(f"数据集已保存：2000个样本，每个样本包含{num_gaussians}组高斯分布")