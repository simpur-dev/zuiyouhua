# Medical image segmentation network based on a multisize convolutional kernel association strategy

Zhihao Lu1 Mingyang Liu1 Biao Cai1 Mingzhe Liu2 Xinyi Xu1 

1College of Computer Science and Cyber Security, Chengdu University of Technology, Chengdu, China 

2School of Data Science and Artifical Intelligence, Wenzhou University of Technology, Wenzhou, China 

## Correspondence

Biao Cai, College of Computer Science and Cyber Security, Chengdu University of Technology, No. 1, East Third Road, Erxianqiao, Chenghua District, Chengdu 610059, China. Email: caibiao@cdut.edu.cn 

Zhihao Lu and Mingyang Liu contributed equally to this study. 

## Funding information

National Natural Science Foundation of China, Grant/Award Number: U19A2086 

## Abstract

Background: Medical image segmentation plays a crucial role in clinical diagnosis and treatment planning by extracting essential information from tissue images. 

Purpose: This research aims to address limitations in current medical image segmentation models by proposing a new CKASnet model that enhances adaptability and efficiency while maintaining segmentation accuracy. 

Methods: The CKASnet model integrates a novel convolutional kernel association strategy (CKAS), which modifies and updates convolutional kernels to improve their receptive fields and adaptability. This approach combines the advantages of transformers’ attention mechanisms with convolutional neural networks (CNNs) to better handle complex medical imaging tasks. 

Results: Experimental evaluations demonstrate that the CKASnet model outperforms existing segmentation models across multiple datasets. It achieves superior segmentation accuracy by effectively learning intricate features without the need for extensive pretraining. 

Conclusions: The CKASnet model represents a significant advancement in medical image segmentation technology, offering enhanced flexibility and performance. Its innovative CKAS demonstrates its potential to improve clinical diagnostic outcomes and pathological analysis. 

## KEYWORDS

convolutional neural networks, deep learning, medical image segmentation, transformer 

## 1 INTRODUCTION

Medical image segmentation is an important tool in computer-aided diagnosis. It helps detect and localize the boundaries of lesions in the image and quickly segment the lesion area, which can speed up the diagnosis and improve the accuracy of the diagnosis of the condition, which is beneficial to both clinicians and patients. Traditional image segmentation methods do not meet the conditions for application in real production environments. Nevertheless, with the development of artificial intelligence1,2 in medicine, the deep neural network model based on UNet3 has improved the segmentation accuracy, which has greatly shortened the process of artificial intelligence involved in assisting in clinical diagnosis. Medical image segmentation models at the current stage commonly adopt a topdown symmetric encoder-decoder structure, which first extracts and compresses (encodes) the input image into the hidden layer space and then further improves the decoder’s parsing accuracy by learning to decode the recognized targets within the image. The structure fuses the original information before encoding while decoding. 

Although existing medical image segmentation models have made significant strides in performance, many key challenges remain to be addressed. First, the inherent locality of convolutional neural networks (CNNs) limits their ability to capture global dependencies, which is particularly insufficient when handling complex structures and multiscale features in medical images. Although the study of RepLKNet4 showed that a small number of large convolutional kernels did not significantly increase Floating Point Operations (FLOPs) and provided a larger effective receptive field than deeper models with small kernels, aligning more closely with human visual perception, the core design of ConvNeXt5 uses the receptive field of large kernels and the inductive bias of CNNs to achieve strong performance in classification and recognition tasks. However, traditional methods that rely only on enlarging kernel sizes to increase the receptive field fail to fully realize the potential advantages of large kernels in the absence of effective optimization strategies. The introduction of transformer6 models offers a novel solution to this problem and has been widely applied in the field of medical image segmentation for computing global attention across feature maps. Through the selfattention mechanism,transformers can model the entire image’s features,7 addressing the limitations of CNNs in extracting local features. However, transformers also have major drawbacks in practical applications, including large parameter scales, low computational efficiency, lengthy training processes, and suboptimal robustness in certain scenarios. 

Based on the current research status of medical image segmentation and the respective advantages and limitations of CNNs and transformers, this paper focuses on integrating the global modeling capabilities of transformers with the efficiency of convolutional operations. We propose a novel solution that attempts to design an efficient,multireceptive-field convolutional kernel optimization strategy to enhance the accuracy and robustness of medical image segmentation tasks. To this end, we introduce an image segmentation network based on the convolutional kernel association strategy (CKAS), which offers a pathway for adaptively calibrating convolutional kernels through attention mechanisms. Unlike traditional methods that apply attention mechanisms directly to feature maps, the CKAS significantly decreases the parameter size and computational complexity of the network while further improving the local receptive field capability of feature extraction. More importantly, it achieves the unification and complementarity of multireceptive-field feature extraction,effectively tackling the challenges of multireceptive-field feature fusion in medical images. The segmentation results on multiple medical image datasets (private dental dataset, Synapse dataset, and ACDC dataset) demonstrate the significant advantages of our method in improving segmentation accuracy and model robustness. The main contributions of this study are as follows. 

1. Proposed the CKAS: By introducing a lightweight attention mechanism, CKAS dynamically updates and calibrates convolutional kernels, building associations between multisize kernels. This function significantly enhances the kernels’ ability to perceive and adapt to features from different receptive fields. 

2. Achieved effective fusion of multireceptive-field features: The designed CKAS module, in combination with the CKAS, establishes strong connections between kernels with different receptive fields, fully exploiting the complementary nature of multiscale features. This fusion mechanism improves the comprehensiveness and precision of feature extraction, enhancing the model’s ability to capture fine-grained and complex information in medical images. 

3. Decoupled training and inference: During training, the CKAS module adaptively optimizes convolutional kernel parameters through back-propagation to meet the specific needs of the task. In inferences, the optimized kernels do not require dynamic adjustments, effectively reducing computational overhead and resource consumption while maintaining strong segmentation performance. 

## 2 RELATED WORKS

## 2.1 Classic CNN network model

As a landmark model for deep learning in medical image segmentation, UNet has become the basic network structure for the semantic segmentation task of medical images. The UNet model mainly consists of four modules: double convolution, downsampling, upsampling, and hopping connection. It adopts a simple structural design to skillfully integrate multiscale deep and shallow features, combines both lightweight and high performance, and has achieved excellent performance in various segmentation tasks.Moreover,its U-shaped coding and decoding structure has become the design paradigm for medical image segmentation models,gradually giving rise to variants, such as UNet++,8 U2-Net,9 and DoubleUNet.10 

ResNet11 was proposed by Kaiming He and others at Microsoft Research.The core design of ResNet is to add a direct connection channel to the network, namely, Highway Network, which retains a certain proportion of the output of the previous network layer. Since the neural network of this layer can learn the residual error of the previous network output without learning the entire output,ResNet is also called a residual network.ResNet effectively solves the problems of a vanishing gradient and exploding gradient, which greatly improves the stability of the model. The designed residual error structure can be well extended to various neutral network models. 

GoogLeNet12 is a new deep learning structure proposed by Christian Szegedy in 2014; before this, AlexNet,13 VGG,14 and other structures were proposed and work by increasing the depth of the network (number of layers) to obtain better training results. However, the increase in the number of layers brings many negative effects,such as over-fit,gradient disappearance,and gradient explosion. 

## 2.2 Models based on transformer

Transformer was proposed by the Google machine translation team in 2017. In contrast to an Recurrent Neural Network (RNN) and a CNN, it completely adopts the self -attention mechanism to carry out machine translation tasks, and it can achieve good results. Compared with a CNN, transformer can well establish long-distance context relationships, expanding the visual receptive field. 

Vision transformer15 (ViT) is a computer vision algorithm inspired by the transformer model, and it has achieved good performance in image classification tasks. ViT applies the standard transformer structure directly to an image by splitting the whole image into small image chunks, and then a sequence of linear embeddings of these small image chunks are used as inputs to the transformer and then trained for image classification using supervised learning. TransUNet16 is one of the first hybrid transformer and CNN models proposed for medical image segmentation, which uses a transformer encoder that feeds into a cascaded convolutional decoder.The unique modeling design produces better results and has become the baseline model for transformer applications in medical images. Further, SwinUNet17 is based on the UNet model with the addition of the swin transformer module,18 and its encoder uses the swin transformer as a feature extractor that divides the input image into small chunks, treats each chunk as a token, and uses the swin transformer for feature extraction. In the decoder, each decoder module uses two swin transformers for feature extraction and then maps the features to the output space for image segmentation. 

## 2.3 Synergistic combination of convolution and attention

Convolutional networks have demonstrated remarkable capabilities in image processing, but they also have limitations.1 Specifically, local receptive fields are unable to adequately express complex structures. Compared with convolution operators,attention mechanisms can effectively aggregate global information.By combining attention mechanisms with convolutional networks, we can overcome the limitations of a single convolutional network in handling a wide range of visual tasks, thereby improving the accuracy and comprehensiveness of image understanding. To this end, several studies have aimed to enhance the expressive power of convolutional networks. Cai et al.20 designed a depthwise (DW) separable convolution-attention module to optimize the feature learning process. Moreover, Chen et al.21 proposed a multibranch module that combines convolution and self -attention operations, enabling the interaction and unification of local and global features. Likewise, Bello et al.22 connected convolutional feature maps to self -attention feature maps, improving performance by directly concatenating convolution and self-attention. 

## 3 METHOD

In this section, we first introduce the overall architecture of the proposed method and then provide a detailed explanation of the characteristics of each component. We constructed a CKASnet network model based on the correlation between convolution kernels of different sizes, using a self -attention mechanism to perform convolution kernel training and updates.This model not only retains the feature of having fewer parameters inherent to convolutional structures but also incorporates the powerful feature extraction capability of self -attention mechanisms, effectively improving the medical-image segmentation performance. 

## 3.1 Overall architecture of CKASnet

The overall architecture of CKASnet is shown in Figure 1. It adopts the commonly used U-shaped network structure in the field of medical image segmentation, which mainly includes the stem, multiple corresponding encoder and decoder layers, upsampling, downsampling, skip connections, and deep supervision23 modules. 

The stem module contains only a 1 × 1 convolution, a batch normalization and a rectified linear unit activation function, which are defined in this paper in its simplest structure and are mainly responsible for the channel expansion of the input feature matrix to enhance the feature representation of a single medical image feature matrix on spatial voxels and to adapt to the requirement of the number of input channels of the main body of the network.We set the number of basic channels to 32 and expand the number of input channels of the medical image characteristics matrix through the stem module. Then, after each downsampling layer, an encoder layer is used for feature extraction. The specific structure of the downsampling module is shown in Figure 2a. This module combines max pooling and DW convolution to address the information loss caused by max pooling, thereby preserving rich semantic information. Moreover, an inverted bottleneck structure is employed to fully leverage the inductive bias of CNN’s affine functions. This capability reduces computational costs and ensures that the scaled feature matrix retains finer details. For the skip connections between the encoder and decoder, a simple yet efficient element-wise addition is employed to fuse the deep features obtained from upsampling with the shallow features, effectively integrating information from different levels. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-06-22/37fae0c0-413e-4884-97a8-81ca8c94ec09/dec25c858c5adf78b4466a1a3ef5e469515fd164a375e114f565769f717b5dbb.jpg)



F I G U R E 1 CKASnet network structure. CKAS, convolutional kernel association strategy.


To enhance the diversity and accuracy of feature extraction, we designed the CKAS block to optimize the performance of convolutional kernels in both the encoder and decoder layers.Each encoder and decoder layer consists of two CKAS blocks, each targeting different stages of feature extraction. The CKAS block integrates the convolutional kernel association strategy, leveraging an attention mechanism to calibrate the convolutional kernels and fuse features from kernels of different sizes. This approach expands the receptive field and also strengthens the complementarity of multireceptive-field features,further improving the fusion capability of multiscale features. 

## 3.2 CKAS block

As can be seen from Figure 2a,the CKAS module exists between a $3 \times 3 \mathsf { D W }$ convolution and a $7 \times 7 \mathsf { D } \mathsf { W }$ convolution.The overall design details are shown in Figure 2b. The $7 \times 7$ convolutional kernel is actually obtained by the $\hphantom { 0 } 3 \times 3$ convolutional kernel through a series of processes. For a 32-channel feature map, the corresponding DW convolution of size $3 \times 3$ has the shape (32, 3, 3). Evidently,one channel corresponds to a $3 \times 3$ convolutional kernel, with a total of 32 convolutional kernels, which is why the DW convolution has channel independence. 

Convolutional Kernel Association Strategy (CKAS): The detailed design of CKAS is shown in Figure 2b. During the training process of the CKAS block, the overall mechanism of CKAS operates in three main steps. In the first step, when the input feature map is initially processed through a $3 \times 3 ~ \mathsf { D W }$ convolution to extract features, we extract the convolution kernel parameters from the $3 \times 3 ~ \mathsf { D W }$ convolution. The kernel size is in_ $\phantom { = } c ^ { j } \times 3 \times 3$ , where in $\_ c ^ { j }$ represents the number of channels of the feature map input to the CKAS block at layer i. 

Subsequently, a kernel upsampling extension method is used to generate a new $7 \times 7$ expanded convolution kernel $W _ { 7 }$ from $W _ { 3 }$ , with a size of 7. Three trainable weight matrices $( \alpha _ { q } , \alpha _ { k }$ , and $\alpha _ { v } )$ , all of the same size as $W _ { 7 }$ , are used to compute with $W _ { 7 }$ , resulting in $W _ { 7 } ^ { q } , W _ { 7 } ^ { k }$ , and $W _ { 7 } ^ { v }$ . These are then subjected to attention computation to derive the final $7 \times 7$ convolution kernel,with the calculation formula as follows: 

$$
W _ {7} ^ {\prime} = \text { Softmax } \left(\frac {W _ {7} ^ {q} \cdot W _ {7} ^ {k}}{\sqrt {i n \_ c ^ {i}}}\right) \cdot W _ {7} ^ {v}, \tag {1}
$$

![image](https://cdn-mineru.openxlab.org.cn/result/2026-06-22/37fae0c0-413e-4884-97a8-81ca8c94ec09/8c4bd9a474f2697c17507bfa6c92726a476ed8670ada6990a219d02cf29843bd.jpg)



F I G U R E 2 Flowchart of CKAS block. CKAS, convolutional kernel association strategy.


where $W _ { 7 } ^ { ' }$ represents the dynamically adjusted convolution kernel with a size of in $c ^ { j } \times 7 \times 7$ after attention computation. In the abovementioned process, the three weight matrices $\alpha _ { q } , \alpha _ { k }$ , and $\alpha _ { v }$ used for computing $W _ { 7 } ^ { q }$ , $W _ { 7 } ^ { k }$ , and $W _ { 7 } ^ { v }$ , respectively, are dependent on backpropagation for parameter updates and influence subsequent computations. Therefore, they need to be initialized before computation. For initialization, we adopt the Minit method, expressed as follows: 

$$
\alpha_ {q}, \alpha_ {k}, \alpha_ {v} = K \text { Minit } (7 \times 7). \tag {2}
$$

After obtaining the convolution kernel $W _ { 7 } ^ { ' }$ , we apply a residual structure in the convolution kernel update process by adding convolution kernel $W _ { 7 }$ and convolution kernel $W _ { 7 } ^ { ' }$ at the corresponding positions, which further enhances the representational ability of the convolution kernels while avoiding information loss.Finally,a normalization operation is performed on the convolution kernel for each channel dimension, resulting in the final $7 \times 7$ convolution kernel $W _ { 7 } ^ { \mathit { f i n a l } }$ . The calculation process is as follows: 

$$
W _ {7} ^ {\text { final }} = \text { Normalization } \left(\sum_ {i = 1} ^ {n = i n _ {-} c} (W _ {7} ^ {\prime} + W _ {7} ^ {\prime})\right). \tag {3}
$$

Unlike traditional methods, the $7 \times 7$ DW convolution kernel is not directly trained but is derived from the $3 \times$ 3 DW convolution kernel. This means that the convolution kernel $W _ { 7 } ^ { f i n a I }$ with a large receptive field is adaptively optimized and generated based on the small receptivefield convolution kernel according to task requirements, allowing it to better adapt to the feature distribution of the input data. This CKAS enhances the network’s flexibility and expressive power. Finally, the optimized convolution kernel $W _ { 7 } ^ { \mathit { f i n a l } }$ is applied to the $7 \times 7$ DW convolution to extract feature information with a larger receptive field from the input feature map input. 

Multireceptive field feature fusion: After optimizing the $7 \times 7$ DW convolution kernel, we fuse the feature information $I _ { c o n v ( 3 \times 3 ) }$ obtained from the $7 \times 7$ DW convolution with the feature information $I _ { c o n v ( 7 \times 7 ) }$ obtained from the original $3 \times 3 ~ \mathsf { D W }$ convolution. The specific operation aims to concatenate them along the channel dimension, merging their feature maps into a richer feature matrix. Then, to further enhance the feature representation capability of the fused features, we perform two convolution operations on the concatenated feature map, effectively extracting multiscale features and achieving deep fusion of feature information. The formula is as follows: 

$$
I _ {\text { output }} = \text { double\_conv } (\text { Concat } (I _ {\text { conv } (3 \times 3)}, I _ {\text { conv } (7 \times 7)})), \tag {4}
$$

where $I _ { o u t p u t }$ represents the multireceptive field feature information obtained from the CKAS block. This multireceptive field feature-fusion strategy allows the network to leverage information captured by small receptive field convolutions and large receptive field convolutions, overcoming the limitations of a single convolution kernel’s receptive field and improving the model’s ability to perceive features at different scales. 

The CKAS block module solves the problem of large parameter quantities caused by introducing transformers into convolutional networks. Compared with the attention calculation of feature maps, the amount and complexity of attention calculation for a convolutional kernel with a size of $3 \times 3$ or $7 \times 7$ is clearly much lower than that of attention calculation for feature maps. Using the attention mechanism to recalibrate the convolutional kernel weight matrix not only plays a deep role in supervising the update of convolutional kernel parameters, but also improves the convolutional kernel’s ability to perceive the local field of view for feature maps. CKAS block uses the larger receptive field of the large convolutional kernel to accept a wider range of semantic information by expanding the 3 × 3-sized core convolutional kernel into a large convolutional kernel. In addition, using the CKAS makes it possible to fuse the features extracted by DW convolution of different sizes and better adapt to the complex feature information that may be contained in the input data. It enables the network to choose a more appropriate convolutional kernel size for the representation features of the dataset, thereby improving the feature extraction ability of the model so that the model can produce outputs more consistently and reliably under the same input data. 

## 3.3 Why choose $7 \times 7$ DW convolution with CKAS over traditional methods?

In traditional CNNs, convolution kernels are typically obtained through direct training,and their receptive fields are usually small. Even when larger convolution kernels are used, traditional convolution methods often fail to fully exploit their advantages in extracting features at different scales. This is primarily because large receptive-field convolution kernels usually need to be trained directly, resulting in a lack of flexible featureadaptation capabilities. To further examine the role of the $7 \times 7$ convolution kernel generated by CKAS in feature extraction within the model, we analyzed attention maps at several key positions in the CKAS block in Figure 3. These include the $3 \times 3 ~ \mathsf { D W }$ convolution, the $7 \times 7$ DW convolution generated by CKAS, and the $1 \times$ 1 convolution at the output of the CKAS Block. Notably, to clearly showcase the effects, we selected the first upsampling layer as an example. Additionally, for comparison, we also examined the attention maps at the corresponding positions in the same structure without using CKAS to optimize the convolution kernel parameters. We displayed the model’s attention performance in both single-class organ and multiclass organ mixed segmentation tasks. 

Based on the feedback from heatmap1, we could observe that after introducing CKAS, the $3 \times 3$ DW convolution could effectively focus the model’s attention on the target organ’s location. However, the attention gradient did not significantly decrease in the organ’s boundary region, making it difficult to capture fine boundary features. In heatmap2, the $3 \times 3$ DW convolution, after being updated by CKAS, showed a stronger ability to focus on the target organ’s edges, especially in regions that required fine segmentation. Further observation of the areas marked by red boxes in Figure 3 reveals that the $7 \times 7$ DW convolution demonstrated more significant interest in the boundary regions between the target organ and adjacent organs, facilitating better capture of complex boundary information. In heatmap3, after feature fusion, the CKAS block leveraged the precise localization capability of the $3 \times$ 3 DW convolution for the target organ, as well as the $7 \times 7$ DW convolution’s advantage in edge-information capture, resulting in segmentation outputs closer to the real situation. This result demonstrates that the CKAS block,through the CKAS,ensured consistency in feature expression across multiple receptive-field convolutions while achieving effective complementarity between features of different receptive fields, significantly improving segmentation performance. 

In contrast, under the traditional convolution update method, although the $3 \times 3$ DW convolution and $7 \times$ 7 DW convolution could recognize features of multiple organs, the attention was scattered in the single-class organ-segmentation task,making it difficult to accurately localize the target organ (as shown in heatmap1_t, heatmap2_t,and heatmap3_t).Furthermore,there was a lack of correlation and collaboration between the convolutions with different receptive fields, preventing complementary feature extraction. As a result, the final multireceptive field feature fusion lacked clear boundary localization. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-06-22/37fae0c0-413e-4884-97a8-81ca8c94ec09/5339a1ef48b2b74ea2717ea6c1f035fd0ef0a7ddc0882165ffbb7d837860dbf7.jpg)



（a)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-06-22/37fae0c0-413e-4884-97a8-81ca8c94ec09/45ae5b1e085d1297079afd25ecd115c58a81582aafd5981c02f7a073728da35d.jpg)



（b)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-06-22/37fae0c0-413e-4884-97a8-81ca8c94ec09/81b9725a3f081d42d4b0e367b8464dda056eb27e87807d2d1098c243307d7c99.jpg)



(c)



F I G U R E 3 (a) Illustration of the heat-map position in the CKAS block; (b) Illustration of the heat-map position with the same structure as CKAS block under the traditional convolution update method; (c) Comparison of heat-map performance for single-class and multiclass organs under the two training methods. CKAS, convolutional kernel association strategy.


## 3.4 Network decoder

For the decoder part, we start from the topmost layer of the model and sequentially perform upsampling through the upsampling module to restore the spatial resolution. 

As shown in Figure 4b, we use transposed DW convolution and bilinear interpolation-based feature fusion for upsampling. After upsampling, the feature maps are concatenated with the outputs from the corresponding encoder layer and then fed into the CKAS block. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-06-22/37fae0c0-413e-4884-97a8-81ca8c94ec09/168ab3e03b1371833768ef0df3b8f0e04c4db7d993fb849cae04fd76b9d434e2.jpg)



FIGURE 4 Flowchart of upper envelope and downsampling modules.


Additionally, a deep supervision module is introduced at each encoder stage. The deep supervision module defines a classifier for the output of the five-layer network architecture, and the classifier is implemented by a $1 \times 1$ convolution. Taking the matrix shape output by the first layer classifier of the network as the baseline, we subject the output matrix of the lower four layers of classifiers to bilinear interpolation of 16 times, 8 times, 4 times, and 2 times from bottom to top. The upper envelope operation ensures that the output matrix of each classifier has the same shape. The formula is as follows: 

$$
\begin{array}{l} \operatorname{LossCE} _ {M _ {i}} \\ = \text { CrossEntropy } (\text { Interpolation } (M _ {i}, \text { Mutiple } _ {i})) i \neq 1, \\ \text { LossDCE } = \text { Dice\_Loss } (M _ {i}), \tag {6} \\ \end{array}
$$

where $M _ { j }$ represents the feature map matrix output by the ith layer classifier, and Mutiplei represents the upper envelope multiple corresponding to the Mi. $L o s s C E _ { M _ { i } }$ represents cross-entropy loss $( j \neq 1 )$ , and LossDCE represents the dice loss function. Finally, the loss of the output matrices of the five classifiers is averaged, and the obtained average is used as the final loss. The formula is as follows: 

$$
\text { Final } _ {\text { loss }} = \operatorname{Avg} \left(\sum_ {i = 1} ^ {5} \text { LossCE } _ {M _ {i}}\right) \times 0. 3 + \text { LossDCE } \times 0. 7. \tag {7}
$$

In particular, the final prediction of the entire network is based on the output of the first layer classifier. 

## 3.5 Differences between training and inference with CKAS

In this study, the CKAS block was designed to optimize the performance of convolutional kernels in the feature extraction process. Specifically, the CKAS module adaptively optimizes the convolutional kernel parameters using the attention mechanism to enhance the representational capability of the $7 \times 7$ convolutional kernels, enabling better capture of multiscale feature information. Although this process is crucial for the training phase, the model operates differently during the inference phase. Figure 5 illustrates the differences in the model’s operation during training and inference with the CKAS, compared with traditional models. 

In the training phase, the CKAS module dynamically adjusts the parameters of the $7 \times 7$ convolutional kernels through the attention mechanism, relying on backpropagation for step-by-step optimization.However, in the inference phase, the parameters of the convolutional kernels have been optimized during training, so dynamic calculation and updating of the kernels are not needed. Here, the network simply loads the trained convolutional kernels for feature extraction, eliminating the need for the CKAS module and thereby improving the inference speed while decreasing computational overhead. Compared with traditional methods, although the CKAS block introduces an attention mechanism to assist in the optimization of the convolutional kernels during the training phase, it avoids the complex attention calculations during model inference, achieving 

Feature Extraction Path - -  Gradient Optimization Path - -  Feature & Gradient Optimization Path - - 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-06-22/37fae0c0-413e-4884-97a8-81ca8c94ec09/386f83633249c84ea2904252f3fe3e9e7fa4e08466b05e31e2db19ea0c3d3480.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-06-22/37fae0c0-413e-4884-97a8-81ca8c94ec09/3fa00ada1d399068c91447372c3e8bf7af5fafbb68188c3539f476250a0a746d.jpg)



Training& Inference Phase (b) Traditional Method



FIGURE 5 Differences in the working mechanism of the CKAS module during training and inference stages, compared with traditional methods. CKAS, convolutional kernel association strategy.


better inference performance while maintaining the same inference results as traditional methods. Additionally, Figure 5 compares the feature extraction and gradient optimization paths of our method with those of traditional methods in both the training and inference phases.It can be seen that during the training phase,our method follows a feature extraction path similar to that of the traditional model but introduces the attention mechanism of CKAS in the gradient optimization path,further adjusting the weight parameters in CKAS during backpropagation to optimize the feature-extraction ability of the 7 × 7 convolution. 

## 4 EXPERIMENTS

## 4.1 Datasets and evaluation indicators

We used three datasets for verification, including two public datasets and one private dataset. The division of the two public datasets adopted the same method as TransUNet.16 

Tooth segmentation dataset: This dataset consists of cone beam computed tomography (CBCT) images of 15 teeth provided by the hospital. Each tooth has 100–110 slices. Stochastic selection was used to designate 20% of the images as the test set out of a total of 1833 slices, and the remaining 80% of images were used as a training set and underwent five-fold cross validation. 

Synapse multiorgan segmentation dataset (Synapse): The Synapse dataset was used to perform 30 abdominal CT scans covering eight abdominal organs (including aorta, gallbladder (GB), spleen, left kidney (KL), right kidney (KR), liver, pancreas, and stomach), resulting in a total of 3779 axial CT images. We validated 18 training cases and 12 cases using stochastic splitting. According to the dataset division method in TransUnet, we adopt the same approach, using 18 cases to construct the training set, with the remaining 12 cases reserved for testing. 

Automated cardiac diagnosis challenge dataset (ACDC): The ACDC dataset uses an MRI scanner to label the left ventricle (LV), right ventricle (RV), and myocardium (MYO) on the MR images of different patients.We divided the dataset into 70 training samples, 10 validation samples, and 20 test samples for training and testing. 

We used two public datasets and one private dataset. The private dataset came from the data of 15 CBCT teeth provided by the hospital, which is a binary classification dataset, and each tooth contains 100–110 slices, for a total of 1833 slices. Of these slices, 20% were randomly selected for test sets, 80% were used as training sets,and 50% were used for cross validation.The public dataset selects two of the most popular multicategorical datasets, one of which is the Synapse multiorgan segmentation dataset, which selects 30 abdominal CT scans. Each CT picture has 85–198 slices, for a total of 3779 axial abdominal clinical CT contrast enhancement images. The dataset contains eight scattered and different sizes of abdominal organ segmentation targets: aorta, GB, KL, KL, liver, pancreas, spleen, stomach. Of these, 18 were randomly selected as training sets, and 12 were used as test sets. The second is the data challenge for automatic cardiac diagnosis (ACDC), which contains MRI scanner images of 100 patients. The dataset contains three segmentation targets with a relatively concentrated distribution, namely, LV, RV, and MYO. Of these, 70 were randomly selected as training sets, 10 were used as validation sets, and 20 were used as test sets. The division method of the two public datasets adopts the same method as TransUNet. 

In this paper, the dice similarity coefficient (DSC (%)) and 95% Hausdorff distance (HD95 (mm)) were used as evaluation indicators to measure the performance of the model on the dataset. The DSC index measures the similarity between the prediction map and the label map. The HD95 index represents the quantization value of 95% of the maximum distance between the image surfaces of the prediction map and the label map. The smaller the value, the better the effect. The calculation formula of the two evaluation indicators is as follows: 

$$
\mathrm{DSC} = \frac {2 \times | X \cap Y |}{| X | + | Y |}, \tag {8}
$$

$$
\mathrm{HD} 9 5 = \max _ {k 9 5 \%} [ d (X, Y), d (X, Y) ], \tag{9}
$$

where X an d Y represent prediction and ground truth, respectively. Since the recognition targets of Synapse are relatively scattered, the simultaneous measurement of DSC and HD95 in this paper could better reflect the effect of the model. Owing to the ACDC and dental datasets, there were few categories, and the distribution was concentrated, so only DSC was used to evaluate them. 

## 4.2 Experimental configuration

The model implementation in this paper was based on PyTorch, and all experiments were conducted on an Nvidia 4090 GPU. To ensure consistency and fairness in the experiments, we adopted the same simple imageaugmentation strategy as TransUnet, which includes random rotation and random flipping, without using any additional data-preprocessing methods. To more intuitively validate the effectiveness of the proposed CKAS block, we adopted a network structure design similar to U-Net, using two CKAS blocks to form the encoder and decoder of each layer. The input image size was uniformly set to $2 2 4 \times 2 2 4$ , with a batch size of 24 for training, and no pretrained parameters were introduced. 


TABLE 1 Ablation experiments on Synapse and ACDC datasets.


<table><tr><td>Method</td><td>Synapse (DSC)</td><td>ACDC (DSC)</td></tr><tr><td>K3</td><td>75.66</td><td>92.11</td></tr><tr><td>K3&amp;K7</td><td>75.08</td><td>92.03</td></tr><tr><td>K3 → Bilinear → K7</td><td>79.38</td><td>92.16</td></tr><tr><td>K3 → CKAS → K7</td><td>82.71</td><td>92.35</td></tr></table>


Abbreviations: ACDC, automated cardiac diagnosis challenge; DSC, Dice similarity coefficient. 


The training for all experiments was conducted over 150 epochs, with the first 50 epochs serving as a warm-up phase and the learning rate being set to 1e-3. In the formal training phase, we used the Adam optimizer with a learning rate of 1e-3, momentum parameters of 0.9 and 0.999, and weight decay of 1e-8. The loss function was a weighted combination of 30% CrossEntropyLoss and 70% DiceLoss. During training, we introduced an early stopping mechanism to halt training when there was no significant improvement in model performance, ensuring efficiency and stability in the training process. The weights of the model at the best performance were selected as the final model weights. In the ablation experiments, we adjusted different components or strategies of the model based on experimental requirements, including removing or modifying key modules, ensuring that each adjusted experiment was conducted under the same training conditions. In the test link, it is consistent with other existing 2D prediction 3D models. Both Synapse and ACDC datasets were trained in 2D and tested in 3D; for the tooth dataset, the training and testing in this paper were in 2D. 

## 4.3 Ablation experiments

## 4.3.1 Validation of convolutional kernel association strategy

To verify the effectiveness of the CKAS proposed in this paper, we conducted related ablation experiments on two public datasets. The ablation experiment was mainly aimed at the configuration of the convolutional kernel size in the CKAS Block module, and we set three ablation conditions. In ablation condition 1, only a DW convolution with size of $3 \times 3$ was used; in ablation condition 2, the DW convolution of $3 \times 3$ and $7 \times 7$ was combined; in ablation condition 3, the DW convolutional kernel of $7 \times 7$ was obtained by bilinear interpolation of the convolutional kernel of $3 \times 3$ to expand the receptive field; ablation condition 4 was to apply the complete CKAS module designed in this paper in the middle of the DW convolution of $3 \times 3$ and $7 \times 7$ . 

The experimental results are shown in Table 1. It can be seen that for a dataset with many categories and scattered datasets, such as Synapse, a single $3 \times 3$ DW convolution could not be used to obtain a good effect. Moreover,even if different sizes of DW convolution were added in order to obtain different receptive fields to improve model performance, the instability of DW convolution could not bring actual effect improvement. After incorporating the CKAS module designed in this paper, we found that the performance effect of the model was significantly improved by about 7 percentage points, which proves the effectiveness of the CKAS module.For a dataset with a small number of categories and concentration, such as ACDC, it was easier to achieve saturated performance, and only a small improvement was observed after adding the CKAS module.From the comparison of the ablation experiments of the two datasets, we conclude that the multiclass classification task requires different receptive fields brought by the convolutional kernels of different sizes, which helps the model capture different features and details in the image, thereby improving the model performance. For the dataset with a single and centralized recognition target, $3 \times 3$ convolution can achieve good results and does not require a larger receptive field to improve the accuracy. 

## 4.3.2 Ablation study heatmap

In the previous exploration of the convolutional kernel mechanism, we demonstrated how the CKAS block attends to features in single-class tasks. However, in multiclass tasks, the challenges faced by the model are more complex, especially when segmenting multiple organs simultaneously, as the features and regions involved are more diverse. Therefore, for the evaluation of the CKAS block’s effectiveness, we had to further explore and analyze its performance under multiclass conditions. 

Figure 6 presents a comparison of Ablation Experiment 2 and our method’s heat maps on the Synapse dataset, illustrating the attention distribution of different models in multiclass tasks. Specifically, the locations displayed in the heat map were aligned with those in Figure 4 for ease of comparison. In heatmap1_t, it can be seen that, without CKAS optimization, the $3 \times 3$ DW convolution network, using the traditional convolution update method, increased its attention to nonsegmented areas as multiclass attention accumulates. This was also evident in heatmap2_t, where the model’s attention remained widely distributed, failing to focus on specific regions of interest. With the fusion of multireceptive field features, in heatmap3_t, even though feature fusion had been applied, the model still lacked clear boundary differentiation in the segmented regions. The attention was too generalized, primarily focusing on the entire image rather than on specific regions that required fine segmentation. This result highlights a key issue with traditional convolution methods: the inability to flexibly adjust attention across different receptive fields, leading to insufficient focus on critical boundaries and fine details, which negatively affects segmentation accuracy. However, with CKAS optimization, the $7 \times 7$ DW convolution significantly enhanced the perception of the target segmentation region’s boundaries (as shown in heatmap2) and guided the small receptive field features from the $3 \times 3 ~ \mathsf { D W }$ convolution during multireceptive field feature fusion. As a result, the CKAS module achieved finer boundary segmentation and more aptly distinguished different segmentation regions in multiclass tasks, improving both the model’s expressiveness and accuracy (as shown in heatmap3). 

In sum, CKAS optimization effectively improved the model’s feature extraction and segmentation accuracy in multiclass tasks by flexibly adjusting the attention distribution of multireceptive field convolution kernels. It significantly enhanced the focus on boundary regions, ensuring more precise and detailed multiorgan segmentation, thereby fully validating the superior performance of the CKAS module in complex tasks. 

## 4.4 Comparison with existing models

To verify the versatility of the model proposed in this paper, we trained the model on three datasets and compared it with other existing models. Since the birth of the VGG network, the convolutional kernel of $3 \times 3$ has become the gold standard and the most commonly used convolutional kernel size in the current neutral network model, while the convolutional kernel of $7 \times 7$ is the most commonly used convolutional kernel size found by researchers through experiments. When the model in this paper was trained for all datasets, the convolutional kernel configuration in the CKAS block module was unified as the convolutional kernel of $\hphantom { 0 } 3 \times 3$ and $7 \times 7$ ,and no specific adjustments were made for the characteristics of the dataset. 

Synapse dataset test: Since the original data source resolution of Synapse is $5 1 2 \times 5 1 2$ , and the resolution used in model training is $2 2 4 \times 2 2 4$ , it was to the original resolution during the test. The experimental results are shown in Table 2. Compared with the improved transformer-related models (TransUNet,16 SwinUNet,17 UCTransNet,24 ST-Unet,25 MissFormer26), the classic CNN model (UNet, $\mathsf { U N e t } + + ^ { 8 } )$ , and the improved ${ \mathsf { S A M e d } } ^ { 2 7 }$ based on Segment Anything,28 the model proposed in this paper achieved a high average DSC and a low average HD95. The segmentation effect for kidney (L), kidney (R), liver, spleen, and stomach also achieved the best results. Although the segmentation results for aorta, GB, and pancreas were not the best, they were also at the mid-to-upper reaches. Figure 7 shows the segmentation results on the Synapse dataset, with the red boxes highlighting the areas where CKASnet performs better in qualitative evaluation. 

![image](https://cdn-mineru.openxlab.org.cn/result/2026-06-22/37fae0c0-413e-4884-97a8-81ca8c94ec09/1595f31225d51498ca4ffd859a7c9905a396d91e1819e05b8745b479c99a1b48.jpg)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-06-22/37fae0c0-413e-4884-97a8-81ca8c94ec09/658fab5161b08b9cd85e75a65255be9b9971957c4aaf1f31749e09d177e89328.jpg)



(b)


![image](https://cdn-mineru.openxlab.org.cn/result/2026-06-22/37fae0c0-413e-4884-97a8-81ca8c94ec09/20e72126243030c21725f0365964489da7184dc1f10e7bbc8bd5c4a8d68a012f.jpg)



（c）



F I G U R E 6 Ablation study heat-map comparison of attention distribution in multicategory segmentation tasks. (a) Original image and corresponding label map. (b) Attention distribution for multicategory organs using CKAS-optimized CKAS block. (c) Attention distribution for multicategory organs using traditional convolution update method in Ablation Study 2. CKAS, convolutional kernel association strategy.



TABLE 2 Experimental results of the Synapse multiorgan dataset (including the corresponding DSC for each organ).


<table><tr><td>Method</td><td>DSC</td><td>HD95</td><td>Aorta</td><td>GB</td><td>KL</td><td>KR</td><td>Liver</td><td>Pancreas</td><td>Spleen</td><td>Stomach</td></tr><tr><td>V-Net</td><td>68.81</td><td>-</td><td>75.34</td><td>51.87</td><td>77.1</td><td>80.75</td><td>87.84</td><td>40.05</td><td>80.56</td><td>56.98</td></tr><tr><td>DARR</td><td>69.77</td><td>-</td><td>74.74</td><td>53.77</td><td>72.31</td><td>73.24</td><td>94.08</td><td>54.18</td><td>89.9</td><td>45.96</td></tr><tr><td>R50-UNet</td><td>74.68</td><td>36.87</td><td>84.18</td><td>62.84</td><td>79.19</td><td>71.29</td><td>93.35</td><td>48.23</td><td>84.41</td><td>73.92</td></tr><tr><td>R50-AttnUNet</td><td>75.57</td><td>36.97</td><td>55.92</td><td>63.91</td><td>79.20</td><td>72.71</td><td>93.56</td><td>49.37</td><td>87.19</td><td>74.95</td></tr><tr><td>UNet</td><td>76.85</td><td>39.70</td><td>89.07</td><td>69.72</td><td>77.77</td><td>68.60</td><td>93.43</td><td>53.98</td><td>86.67</td><td>75.58</td></tr><tr><td>TransUNet</td><td>77.48</td><td>31.69</td><td>87.23</td><td>63.13</td><td>81.87</td><td>77.02</td><td>91.51</td><td>45.99</td><td>81.99</td><td>73.95</td></tr><tr><td>UNet++</td><td>78.13</td><td>25.65</td><td>89.27</td><td>62.35</td><td>83.00</td><td>78.98</td><td>94.53</td><td>56.70</td><td>85.99</td><td>74.20</td></tr><tr><td>SwinUNet</td><td>79.13</td><td>21.55</td><td>85.47</td><td>66.53</td><td>83.28</td><td>79.61</td><td>94.29</td><td>56.58</td><td>90.66</td><td>76.60</td></tr><tr><td>UCTransNet</td><td>78.05</td><td>30.20</td><td>87.80</td><td>61.13</td><td>84.30</td><td>79.43</td><td>93.37</td><td>57.90</td><td>88.25</td><td>72.21</td></tr><tr><td>ST-Unet</td><td>78.86</td><td>20.37</td><td>85.56</td><td>69.05</td><td>85.81</td><td>73.04</td><td>95.13</td><td>60.23</td><td>89.15</td><td>72.78</td></tr><tr><td>SAMed</td><td>81.88</td><td>20.64</td><td>87.77</td><td>69.11</td><td>80.45</td><td>79.95</td><td>94.80</td><td>72.17</td><td>88.72</td><td>82.06</td></tr><tr><td>MissFormer</td><td>81.96</td><td>18.20</td><td>86.99</td><td>68.65</td><td>85.21</td><td>82.00</td><td>94.41</td><td>65.67</td><td>91.92</td><td>80.81</td></tr><tr><td>CKASnet(Ours)</td><td>82.71</td><td>17.11</td><td>89.11</td><td>66.71</td><td>85.63</td><td>82.68</td><td>95.54</td><td>66.95</td><td>93.56</td><td>82.49</td></tr></table>


Abbreviations: DSC, Dice similarity coefficient; GB, gallbladder; HD, Hausdorff distance; KL, left kidney; KR, kidney right. 


![image](https://cdn-mineru.openxlab.org.cn/result/2026-06-22/37fae0c0-413e-4884-97a8-81ca8c94ec09/a3edd375f0d2ba859688daaa8cad643e917518f72187ecffdacbb47da642db5b.jpg)



FIGURE 7 Results of the visualization comparison with existing models on the Synapse multiorgan CT dataset. CT, computed tomography.


ACDC dataset test: Since the resolution of the original data source of the ACDC is different and close to the pixel ratio of 224 × 224,the experiment uniformly treated the original image and labeled it as 224 × 224 resolution through spline interpolation. The experimental results are shown in Table 3.Compared with the two CNN models R50-UNet and R50-AttnUNet,the model in this paper achieved an improvement of more than 4 percentage points, resulting in a large gap; compared with the two transformer-based models of TransUNet and SwinUNet, it also opened up a difference of more than 2 percentage points; in the comparison with 3D models (nnUNet,29 nnFormer,30 UNETR,31 Cotr,32 and TransHRNet33) that can better learn the spatial voxel features of medical images, there was also an improvement of nearly 1 percentage point. The model in this paper not only achieved the highest average DSC but also the highest DSC in the two regions of the right ventricle and myocardium, only 0.47 percentage points worse in the segmentation performance of the left ventricle. The score of the overall index reached more than 90, meaning that it has a practical and effective auxiliary effect on the medical tasks in the actual production environment. 

In Figure 8, qualitative results on the ACDC dataset are presented. 

Tooth segmentation dataset test: The original resolution of the tooth data is relatively small and not uniform, 


TABLE 3 Experimental results of the ACDC cardiac dataset (including DSCs for each region of the heart).


<table><tr><td>Method</td><td>DSC</td><td>RV</td><td>Myo</td><td>LV</td></tr><tr><td>R50-AttnUNet</td><td>86.75</td><td>87.58</td><td>79.20</td><td>93.47</td></tr><tr><td>R50-UNet</td><td>87.55</td><td>87.10</td><td>80.63</td><td>94.92</td></tr><tr><td>TransUNet</td><td>89.71</td><td>88.86</td><td>84.53</td><td>95.73</td></tr><tr><td>SwinUNet</td><td>90.00</td><td>88.55</td><td>85.62</td><td>95.83</td></tr><tr><td>UNETR</td><td>86.76</td><td>80.48</td><td>86.15</td><td>93.64</td></tr><tr><td>nnUNet</td><td>91.61</td><td>90.24</td><td>89.24</td><td>95.36</td></tr><tr><td>nnFormer</td><td>91.78</td><td>90.22</td><td>89.53</td><td>95.59</td></tr><tr><td>Cotr</td><td>91.05</td><td>89.06</td><td>88.86</td><td>95.23</td></tr><tr><td>TransHRNet</td><td>91.02</td><td>89.40</td><td>88.58</td><td>95.07</td></tr><tr><td>CKASnet(Ours)</td><td>92.35</td><td>91.74</td><td>89.95</td><td>95.36</td></tr></table>


Abbreviations: ACDC, automated cardiac diagnosis challenge; DSC, Dice similarity coefficient; LV, left ventricle; Myo, myocardium; RV, right ventricle. 


![image](https://cdn-mineru.openxlab.org.cn/result/2026-06-22/37fae0c0-413e-4884-97a8-81ca8c94ec09/75a0ecd79f4aa500e6237f7b5faa5c6e8d0334a389854d4b69152fb85296db7f.jpg)



FIGURE 8 Results of the visualization comparison with the state of art model on the ACDC dataset. ACDC, automated cardiac diagnosis challenge.


such as (68, 78), (65, 74), but it was still uniformly scaled to 224 × 224 during training, and it was restored to the original resolution for calculation during testing. The experimental results are shown in Table 4. For this comparison, two classic CNN models and two representative models based on transformer were selected, and the model in this paper still achieved the highest average DSC. Compared with UNet, the improvement reached an astonishing 10 percentage points, and the improved U2Net based on UNet also increased by 10 percentage points; compared with TransUNet and SwinUNet, the two models that performed well, the model in this paper also exceeded 2 percentage points, reaching more than 90. Judging from the experimental results, it undoubtedly reached the level of production environment application. Some prediction effects are shown in Figure 9. 


TABLE 4 Experimental results of the dental dataset.


<table><tr><td>Method</td><td>DSC</td></tr><tr><td>UNet</td><td>81.33</td></tr><tr><td>U2Net</td><td>81.69</td></tr><tr><td>TransUNet</td><td>89.42</td></tr><tr><td>SwinUNet</td><td>89.56</td></tr><tr><td>CKASnet(Ours)</td><td>91.62</td></tr></table>


Abbreviation: DSC, Dice similarity coefficient. 


![image](https://cdn-mineru.openxlab.org.cn/result/2026-06-22/37fae0c0-413e-4884-97a8-81ca8c94ec09/ca14c90309994b222ca814196ebb10e29bc0f5e422373cc8bb3a03bcd3738bf6.jpg)



F I G U R E 9 Prediction effect of CKASnet in the tooth dataset part. CKAS, convolutional kernel association strategy



TABLE 5 Comparison of different model parameters and DSC scores on the Synapse and ACDC datasets.


<table><tr><td rowspan="2">Architectures</td><td rowspan="2">Param (M)</td><td rowspan="2">FLOPs (G)</td><td colspan="2">Dataset</td></tr><tr><td>Synapse (DSC)</td><td>ACDC (DSC)</td></tr><tr><td>UNet</td><td>14.80</td><td>50.30</td><td>76.85</td><td>89.76</td></tr><tr><td>TransUNet</td><td>105.00</td><td>56.70</td><td>77.48</td><td>89.71</td></tr><tr><td>UCTransNet</td><td>65.60</td><td>63.20</td><td>78.05</td><td>90.65</td></tr><tr><td>Swin-UNet</td><td>82.30</td><td>67.30</td><td>79.13</td><td>90.00</td></tr><tr><td>CKASnet (Ours)</td><td>14.70</td><td>20.50</td><td>82.71</td><td>92.35</td></tr></table>


Abbreviations: ACDC, automated cardiac diagnosis challenge; DSC, Dice similarity coefficient. 


## 4.5 Parameter and complexity comparison and advantage analysis

We compared the CKASnet network with other experimental networks in detail in terms of parameter quantity and float-point arithmetic quantity. We selected four models and experimented on the Synapse dataset and the ACDC dataset for comparison. The comparison results are shown in Table 5,where the lowest parameter quantity and FLOPs are expressed in bold.The Synapse dataset and ACDC dataset worked best, shown in bold underscore. We also found that the parameter quantity and FLOPs of CKASnet were the lowest among all the models in Table 5. The parameter quantity was only comparable to that of UNet, and the computational quantity was even less than half of that of UNet, but the performance of the image partition task was excellent. The DSC on the Synapse and ACDC datasets was 82.71 and 92.35, respectively. It can be seen that CKASnet achieved efficient image partitioning under limited computing resources by updating the convolutional kernel through attention. 

## 5 CONCLUSION

The CKAS proposed in this paper offers an innovative solution for completing medical image segmentation tasks by combining the advantages of CNNs and Transformers, overcoming the challenges in multireceptive field feature extraction. By presenting a lightweight attention mechanism, the CKAS module adaptively optimizes the convolution kernels, improving their ability to perceive features at different scales. Moreover, by decoupling the model’s operations during the training and testing stages, CKAS effectively decreases computational and memory overhead during inferences, allowing the model to maintain the same inference speed as traditional convolution models, albeit with higher segmentation accuracy. The core advantage of CKASnet lies in its effective fusion of multireceptive field features through the CKAS. Compared with traditional convolution methods, CKAS forms a tight connection between convolution kernels with varying receptive fields, allowing the model to leverage multiscale feature information simultaneously, significantly improving the extraction of fine-grained features. Experimental results on multiple medical image datasets, including a private dental dataset, the Synapse dataset, and the ACDC dataset, show that CKAS performed excellently in multiclass segmentation tasks. In conclusion, the CKAS module successfully achieves the effective fusion of multireceptive field features through adaptive convolution kernel optimization, enhancing the accuracy and robustness of medical image segmentation, indicating its broad application prospects. Future research can explore the application of the CKAS module in other fields and tasks, advancing the development of smarter, more efficient medical-image processing technologies. 

## ACKNOWLEDGMENTS



29. Isensee F, Jaeger PF, Kohl SAA, Petersen J, Maier-Hein KH. nnu-net: a self -configuring method for deep learning-based biomedical image segmentation. Nat Methods. 2020;18(2):203- 211. doi:10.1038/s41592-020-01008-z 



The research was funded by the National Natural Science Foundation of China under Grant U19A2086. 



30. Zhou HY, Guo J, Zhang Y, et al. nnFormer: volumetric medical image segmentation via a 3d transformer. IEEE Trans Image Process. 2023;32:4036-4045. doi:10.1109/TIP.2023.3293771 



## CONFLICT OF INTEREST STATEMENT



31. Hatamizadeh A, Tang Y, Nath V, et al. UNETR: Transformers for 3D Medical Image Segmentation.Accessed March 6,2024.http:// arxiv.org/abs/2103.10504 



The authors have no conflicts to disclose. 



32. Xie Y, Zhang J, Shen C, Xia Y. Cotr: Efficiently bridging cnn and transformer for 3d medical image segmentation. Springer-Verlag; 2021:171-180. doi:10.1007/978-3-030-87199-4_16 



## DATA AVAILABILITY STATEMENT

Due to privacy reasons, the data used in this study cannot be publicly shared. 

## REFERENCES



1. Cai B,Wang M,Chen Y,Hu Y,Liu M.Mff-net:a multi-feature fusion network for community detection in complex network. Knowledge Based Syst. 2022;252:109408. doi:10.1016/j.knosys.2022. 109408 





2. Cai B, Wang Y, Zeng L, Hu Y, Li H. Edge classification based on convolutional neural networks for community detection in complex network. Physica A. 2020;556:124826. doi:10.1016/j.physa. 2020.124826 





3. Ronneberger O, Fischer P, Brox T. U-net: Convolutional networks for biomedical image segmentation. In: Navab N, Hornegger J, Wells WM, Frangi AF, eds. Medical Image Computing and Computer-Assisted Intervention – MICCAI 2015, Springer International Publishing; 2015:234-241. 





4. Ding X,Zhang X,Han J,Ding G.Scaling up your kernels to 31×31: Revisiting large kernel design in cnns. In: 2022 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). IEEE; 2022:11953-11965. doi:10.1109/CVPR52688.2022. 01166 





5. Liu Z, Mao H, Wu CY, Feichtenhofer C, Darrell T, Xie S. A convnet for the 2020s. In: 2022 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). IEEE; 2022:11966- 11976. doi:10.1109/CVPR52688.2022.01167 





6. Vaswani A, Shazeer N, Parmar N, Uszkoreit J, Jones L, Gomez AN, Kaiser L, Polosukhin I: Attention is all you need. In: Proceedings of the 31st International Conference on Neural Information Processing Systems. NIPS’ 17, pp. 6000–6010. https://arxiv.org/ abs/1706.03762 





7. Cao D, Cai B, Liu M. FlowgateUNet: Dental CT image segmentation network based on FlowFormer and gated attention. SIViP. 2024;18(2):1175-1182. doi:10.1007/s11760-023-02765-y 





8. Zhou Z,Siddiquee MMR,Tajbakhsh N,Liang J.Unet++:A nested u-net architecture for medical image segmentation. In: Stoyanov D, Taylor Z, Carneiro G, et al., eds. Deep Learning in Medical Image Analysis and Multimodal Learning for Clinical Decision Support. Springer; 2018:3-11. 





9. Qin X, Zhang Z, Huang C, Dehghan M, Zaiane OR, Jagersand M. U2-net: going deeper with nested u-structure for salient object detection. Pattern Recognit. 2020;106:107404. doi:10. 1016/j.patcog.2020.107404 





10. Jha D, Riegler MA, Johansen D, Halvorsen P, Johansen HD. Doubleu-net: a deep convolutional neural network for medical image segmentation. In: 2020 IEEE 33rd International Symposium on Computer-Based Medical Systems (CBMS). IEEE; 2020:558-564. doi:10.1109/CBMS49503.2020. 00111 





11. He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. In: 2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR). IEEE; 2016:770–778. doi:10.1109/ CVPR.2016.90 





12. Szegedy C, Liu W, Jia Y, et al. Going deeper with convolutions. In: 2015 IEEE Conference on Computer Vision and Pattern Recognition (CVPR). IEEE; 2015:1-9. doi:10.1109/CVPR.2015. 7298594 





13. Krizhevsky A, Sutskever I, Hinton GE. Imagenet classification with deep convolutional neural networks. Commun ACM. 2017;60(6):84-90. doi:10.1145/3065386 





14. Simonyan K,Zisserman A.Very Deep Convolutional Networks for Large-Scale Image Recognition. Published online April 10, 2015. https://arxiv.org/abs/1409.1556 





15. Dosovitskiy A, Beyer L, Kolesnikov A, et al. An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. Published online June 3, 2021. https://arxiv.org/abs/2010. 11929 





16. Chen J, Lu Y, Yu Q, et al. TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation. Published online February 8, 2021. doi:10.48550/arXiv.2102.04306 





17. Cao H, Wang Y, Chen J, et al. Swin-unet: Unet-like pure transformer for medical image segmentation. In: ECCV Workshops; 2021. doi:10.48550/arXiv.2105.05537 





18. Liu Z, Lin Y, Cao Y, et al. Swin transformer: Hierarchical vision transformer using shifted windows. In: 2021 IEEE/CVF International Conference on Computer Vision (ICCV). IEEE; 2021:9992-10002. doi:10.1109/ICCV48922.2021.00986 





19. Wang X, Girshick R, Gupta A, He K. Non-local neural networks. In: 2018 IEEE/CVF Conference on Computer Vision and Pattern Recognition. IEEE; 2018:7794-7803. doi:10.1109/CVPR. 2018.00813 





20. Cai B, Liu M, Lu Z, Liu M. Ck-attnet: medical image segmentation network based on convolutional kernel attention.Comput Biol Med. 2024;183:109300. doi:10.1016/j.compbiomed.2024.109300 





21. Chen X, Wang H, Ni B. X-volution: On the unification of convolution and self-attention. Published online June 7, 2021. doi:10. 48550/arXiv.2106.02253 





22. Bello I, Zoph B, Le Q, Vaswani A, Shlens J. Attention augmented convolutional networks. In: 2019 IEEE/CVF International Conference on Computer Vision (ICCV). IEEE; 2019:3285-3294. doi:10. 1109/ICCV.2019.00338 





23. Lee CY, Xie S, Gallagher P, Zhang Z, Tu Z. Deeply-Supervised Nets. Published online September 25, 2014. https://arxiv.org/abs/ 1409.5185 





24. Wang H, Cao P, Wang J, Zaiane OR. UCTransNet: Rethinking the Skip Connections in U-Net from a Channel-wise Perspective with Transformer. Accessed August 2, 2023. http://arxiv.org/abs/2109. 04335 





25. Zhang J, Qin Q, Ye Q, Ruan T. St-unet: swin transformer boosted u-net with cross-layer feature enhancement for medical image segmentation. Comput Biol Med. 2023;153:106516. doi:10.1016/ j.compbiomed.2022.106516 





26. Huang X, Deng Z, Li D, Yuan X, Fu Y. Missformer: an effective transformer for 2d medical image segmentation.IEEE Trans Med Imaging. 2023;42(5):1484-1494. doi:10.1109/TMI.2022.3230943 





27. Zhang K,Liu D.Customized Segment Anything Model for Medical Image Segmentation. Published online October 17, 2023. doi:10. 48550/arXiv.2304.13785 





28. Kirillov A, Mintun E, Ravi N, et al. Segment Anything. Published online April 5, 2023. doi:10.48550/arXiv.2304.02643 





33. Yan Q, Liu S, Xu S, et al. 3d medical image segmentation using parallel transformers. Pattern Recognit. 2023;138:109432. doi:10. 1016/j.patcog.2023.109432 



How to cite this article: Lu Z, Liu M, Cai B, Liu M, Xu X. Medical image segmentation network based on a multisize convolutional kernel association strategy. Med Phys. 2025;1-17. https://doi.org/10.1002/mp.17730 