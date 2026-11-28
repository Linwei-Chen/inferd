// 只校验模型配置和 safetensors 头部，无需加载权重、构建 metallib 或启动服务。
#include "../src/glm5_next_checkpoint.h"

int main(int argc, char** argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: glm5_next_check <model_dir>\n");
    return 2;
  }
  try {
    const Checkpoint ck(argv[1]);
    const glm5_next::Weights weights(ck);
    printf("GLM-5.3-Flash text layout: %d KDA, %d DSA layers; MTP %s; %.2f GiB\n",
           glm5_next::Shape::kda_layers, glm5_next::Shape::dsa_layers,
           weights.shape.mtp ? "present and validated" : "absent", weights.bytes / 1073741824.0);
    for (auto [bits, count] : weights.matrices) printf("%d-bit: %zu matrices\n", bits, count);
  } catch (const std::exception& e) {
    fprintf(stderr, "GLM-5.3-Flash checkpoint rejected: %s\n", e.what());
    return 1;
  }
}
