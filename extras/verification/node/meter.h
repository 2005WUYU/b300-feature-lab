#pragma once
#include <nvml.h>
#include <unistd.h>
#include <stdexcept>
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
struct Payload {
 nvmlDevice_t h;
 long long tx,rx,stamp;
 void init(int gpu) {
   char pci[40];
   if(cudaDeviceGetPCIBusId(pci,sizeof pci,gpu)!=cudaSuccess || nvmlDeviceGetHandleByPciBusId_v2(pci,&h)!=NVML_SUCCESS)throw std::runtime_error("PCI handle");
 }
 void get(){
   nvmlFieldValue_t f[2]={};f[0].fieldId=NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_TX;f[1].fieldId=NVML_FI_DEV_NVLINK_THROUGHPUT_DATA_RX;
   f[0].scopeId=f[1].scopeId=0xffffffffu;
   if(nvmlDeviceGetFieldValues(h,2,f)!=NVML_SUCCESS)throw std::runtime_error("NVML throughput");
   for(auto &v:f)if(v.nvmlReturn!=NVML_SUCCESS || v.valueType!=NVML_VALUE_TYPE_UNSIGNED_LONG_LONG)throw std::runtime_error("counter unavailable");
   tx=f[0].value.ullVal*1024;rx=f[1].value.ullVal*1024; stamp=f[0].timestamp;
 }
};
