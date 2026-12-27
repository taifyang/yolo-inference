/* 
 * @Author: taifyang
 * @Date: 2026-01-03 21:57:36
 * @LastEditTime: 2026-10-15 23:30:25
 * @Description: source file for YOLO tensorrt semantic segmentation
 */

#include "yolo_tensorrt.h"
#include "cuda/preprocess.cuh"
#include "cuda/postprocess.cuh"

void YOLO_TensorRT_Semantic::init(const Algo_Type algo_type, const Device_Type device_type, const Model_Type model_type, const std::string model_path)
{	
	if (algo_type != YOLOv8 && algo_type != YOLOv11 && algo_type != YOLOv12 && algo_type != YOLO26)
	{
		std::cerr << "unsupported algo type!" << std::endl;
		std::exit(-1);
	}
	YOLO_TensorRT::init(algo_type, device_type, model_type, model_path);
	YOLO_Semantic::init(algo_type, device_type, model_type, model_path);

	m_task_type = Semantic;

#ifdef _CUDA_PREPROCESS
	cudaMalloc(&m_input, m_max_input_size);
#else
	cudaMallocHost(&m_input, m_max_input_size);
#endif // _CUDA_PREPROCESS
	cudaMallocHost(&m_output0_host, sizeof(float) * m_output_numdet);

	cudaMalloc(&m_input_device, sizeof(float) * m_input_numel);
	cudaMalloc(&m_output0_device, sizeof(float) * m_output_numdet);

	m_bindings.push_back(m_input_device);
	m_bindings.push_back(m_output0_device);

#ifdef _CUDA_PREPROCESS
	cudaMallocHost(&m_d2s_host, sizeof(float) * 6);
	cudaMalloc(&m_d2s_device, sizeof(float) * 6);
	cudaMallocHost(&m_s2d_host, sizeof(float) * 6);
	cudaMalloc(&m_s2d_device, sizeof(float) * 6);
#endif // _CUDA_PREPROCESS

#ifdef _CUDA_POSTPROCESS
	cudaMalloc(&m_mask_device, m_max_input_size);

	cudaMallocPitch(reinterpret_cast<void**>(&m_scale_crop_device), &m_scale_crop_pitch, m_max_input_width * sizeof(uint8_t), m_max_input_height);
	cudaMallocPitch(reinterpret_cast<void**>(&m_scale_tmp_out_device), &m_scale_tmp_out_pitch, m_max_input_width * sizeof(uint8_t), m_max_input_height);
#endif // _CUDA_POSTPROCESS
}

void YOLO_TensorRT_Semantic::pre_process()
{	
	YOLO_TensorRT_Detect::pre_process();
}

void YOLO_TensorRT_Semantic::process()
{
	m_execution_context->executeV2(m_bindings.data());

#ifndef _CUDA_POSTPROCESS
	cudaMemcpy(m_output0_host, m_output0_device, sizeof(uint8_t) * m_output_numdet, cudaMemcpyDeviceToHost);
#endif // !_CUDA_POSTPROCESS
}

void YOLO_TensorRT_Semantic::post_process()
{	
	m_mask = cv::Mat::zeros(m_image.size(), CV_8UC1);

#ifdef _CUDA_POSTPROCESS
	cuda_scale_mask(m_output0_device, m_mask_device, m_input_size, m_image.size(),
	                m_scale_crop_device, m_scale_tmp_out_device, m_scale_crop_pitch, m_scale_tmp_out_pitch);
	cudaMemcpy(m_mask.data, m_mask_device, sizeof(uint8_t) * m_image.cols * m_image.rows, cudaMemcpyDeviceToHost);
#else
	cv::Mat output = cv::Mat::zeros(m_input_size, CV_8UC1);
	std::copy(m_output0_host, m_output0_host + m_output_numdet, output.data);
	scale_mask(output, m_mask, m_input_size, m_image.size());
#endif // _CUDA_POSTPROCESS

	if (m_draw_result)
	{
		draw_result();
	}
}

void YOLO_TensorRT_Semantic::release()
{
	YOLO_TensorRT::release();

	cudaFree(m_output0_device);

#ifdef _CUDA_PREPROCESS
	cudaFree(m_d2s_device);
	cudaFree(m_s2d_device);
	cudaFreeHost(m_d2s_host);
	cudaFreeHost(m_s2d_host);
	cudaFree(m_input);
#else
	cudaFreeHost(m_input);
#endif // _CUDA_PREPROCESS

#ifdef _CUDA_POSTPROCESS
	cudaFree(m_mask_device);
	cudaFree(m_scale_crop_device);
	cudaFree(m_scale_tmp_out_device);
#endif // _CUDA_POSTPROCESS
}