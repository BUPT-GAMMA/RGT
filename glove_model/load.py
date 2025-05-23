from gensim.models import KeyedVectors

# 指定模型路径
model_path = "/home/zqm/GeoGFM/Geo-GFM-16032/glove_model/glove-wiki-gigaword-100.model"

# 加载模型
model = KeyedVectors.load(model_path)

# 测试是否加载成功
print(model.most_similar("computer"))
