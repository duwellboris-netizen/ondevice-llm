#include <stdio.h>
#include <android/NeuralNetworks.h>

int main(void) {
    uint32_t n = 0;
    int rc = ANeuralNetworks_getDeviceCount(&n);
    printf("getDeviceCount rc=%d count=%u\n", rc, n);
    for (uint32_t i = 0; i < n; i++) {
        ANeuralNetworksDevice* d = NULL;
        if (ANeuralNetworks_getDevice(i, &d) != ANEURALNETWORKS_NO_ERROR || !d) continue;
        const char* name = NULL; int32_t type = -1; const char* ver = NULL;
        ANeuralNetworksDevice_getName(d, &name);
        ANeuralNetworksDevice_getType(d, &type);
        ANeuralNetworksDevice_getVersion(d, &ver);
        int64_t fl = -1; ANeuralNetworksDevice_getFeatureLevel(d, &fl);
        printf("device[%u]: name=%s type=%d version=%s featureLevel=%lld\n",
               i, name ? name : "?", type, ver ? ver : "?", (long long) fl);
    }
    return 0;
}
