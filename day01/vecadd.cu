
#include "cuda_runtime.h"
#include "device_launch_parameters.h"

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define VECTOR_SIZE 1020
#define BLOCL_SIZE 13

__global__ void vecAdd(float* vecA, float* vecB, float* vecC, int numOfData) {
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < numOfData) {
		vecC[idx] = vecA[idx] + vecB[idx];
	}
}

int main(void) {
	cudaError_t res = cudaSuccess;
	int exitCode = EXIT_SUCCESS;

	float* hVecA;
	float* hVecB;
	float* hVecC;
	float* hVecD;

	float* dVecA;
	float* dVecB;
	float* dVecC;

	hVecA = (float*)malloc(VECTOR_SIZE * sizeof(float));
	if (hVecA == NULL) {
		fprintf(stderr, "failed to allocate memory to host vector A");
		exitCode = EXIT_FAILURE;
		goto exit;
	}

	hVecB = (float*)malloc(VECTOR_SIZE * sizeof(float));
	if (hVecB == NULL) {
		fprintf(stderr, "failed to allocate memory to host vector B");
		exitCode = EXIT_FAILURE;
		goto freeHA;
	}

	hVecC = (float*)malloc(VECTOR_SIZE * sizeof(float));
	if (hVecC == NULL) {
		fprintf(stderr, "failed to allocate memory to host vector C");
		exitCode = EXIT_FAILURE;
		goto freeHB;
	}

	hVecD = (float*)malloc(VECTOR_SIZE * sizeof(float));
	if (hVecD == NULL) {
		fprintf(stderr, "failed to allocate memory to host vector D");
		exitCode = EXIT_FAILURE;
		goto freeHC;
	}

	for (int i = 0; i < VECTOR_SIZE; ++i) {
		hVecA[i] = rand() / RAND_MAX;
		hVecB[i] = rand() / RAND_MAX;
	}

	res = cudaMalloc((void**)&dVecA, VECTOR_SIZE * sizeof(float));
	if (res != cudaSuccess) {
		fprintf(stderr, "failed to allocate memory to device vector A");
		exitCode = EXIT_FAILURE;
		goto freeHD;
	}

	res = cudaMalloc((void**)&dVecB, VECTOR_SIZE * sizeof(float));
	if (res != cudaSuccess) {
		fprintf(stderr, "failed to allocate memory to device vector B");
		exitCode = EXIT_FAILURE;
		goto freeDA;
	}

	res = cudaMalloc((void**)&dVecC, VECTOR_SIZE * sizeof(float));
	if (res != cudaSuccess) {
		fprintf(stderr, "failed to allocate memory to device vector C");
		exitCode = EXIT_FAILURE;
		goto freeDB;
	}

	res = cudaMemcpy(dVecA, hVecA, VECTOR_SIZE * sizeof(float), cudaMemcpyHostToDevice);
	if (res != cudaSuccess) {
		fprintf(stderr, "failed to copy memory from host vector A to device vector A");
		exitCode = EXIT_FAILURE;
		goto freeDC;
	}

	res = cudaMemcpy(dVecB, hVecB, VECTOR_SIZE * sizeof(float), cudaMemcpyHostToDevice);
	if (res != cudaSuccess) {
		fprintf(stderr, "failed to copy memory from host vector B to device vector B");
		exitCode = EXIT_FAILURE;
		goto freeDC;
	}

	dim3 blockDim(BLOCL_SIZE);
	dim3 gridDim((VECTOR_SIZE + blockDim.x - 1) / blockDim.x);
	vecAdd << <gridDim, blockDim >> > (dVecA, dVecB, dVecC, VECTOR_SIZE);
	res = cudaGetLastError();
	if (res != cudaSuccess) {
		fprintf(stderr,"failed to run vector addition in kernel");
		exitCode = EXIT_FAILURE;
		goto freeDC;
	}

	res = cudaMemcpy(hVecC, dVecC, VECTOR_SIZE * sizeof(float), cudaMemcpyDeviceToHost);
	if (res != cudaSuccess) {
		fprintf(stderr, "failed to copy memory from device vector C to host vector C");
		exitCode = EXIT_FAILURE;
		goto freeDC;
	}

	// test result
	float epsilon = 1e-5;
	for (int i = 0; i < VECTOR_SIZE; ++i) {
		hVecD[i] = hVecA[i] + hVecB[i];
		if (fabs(hVecC[i] - hVecD[i]) > epsilon) {
			fprintf(stderr, "failed to calculate vecotr addition in kernel");
			exitCode = EXIT_FAILURE;
			goto freeDC;
		}
	}

	printf("Correctly calculate vector addition in kernel");


freeDC:
	cudaFree(dVecC);
freeDB:
	cudaFree(dVecB);
freeDA:
	cudaFree(dVecA);
freeHD:
	free(hVecD);
freeHC:
	free(hVecC);
freeHB:
	free(hVecB);
freeHA:
	free(hVecA);
exit:
	return exitCode;
}