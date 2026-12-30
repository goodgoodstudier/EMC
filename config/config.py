import os
import torch

VOC_CLASSES = [
    'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
    'bus', 'car', 'cat', 'chair', 'cow',
    'diningtable', 'dog', 'horse', 'motorbike', 'person',
    'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
]

COCO_ID_TO_NAME = {
    1: 'person', 2: 'bicycle', 3: 'car', 4: 'motorcycle', 5: 'airplane',
    6: 'bus', 7: 'train', 8: 'truck', 9: 'boat', 10: 'traffic light',
    11: 'fire hydrant', 13: 'stop sign', 14: 'parking meter', 15: 'bench',
    16: 'bird', 17: 'cat', 18: 'dog', 19: 'horse', 20: 'sheep',
    21: 'cow', 22: 'elephant', 23: 'bear', 24: 'zebra', 25: 'giraffe',
    27: 'backpack', 28: 'umbrella', 31: 'handbag', 32: 'tie', 33: 'suitcase',
    34: 'frisbee', 35: 'skis', 36: 'snowboard', 37: 'sports ball', 38: 'kite',
    39: 'baseball bat', 40: 'baseball glove', 41: 'skateboard', 42: 'surfboard',
    43: 'tennis racket', 44: 'bottle', 46: 'wine glass', 47: 'cup',
    48: 'fork', 49: 'knife', 50: 'spoon', 51: 'bowl', 52: 'banana',
    53: 'apple', 54: 'sandwich', 55: 'orange', 56: 'broccoli', 57: 'carrot',
    58: 'hot dog', 59: 'pizza', 60: 'donut', 61: 'cake', 62: 'chair',
    63: 'couch', 64: 'potted plant', 65: 'bed', 67: 'dining table',
    70: 'toilet', 72: 'tv', 73: 'laptop', 74: 'mouse', 75: 'remote',
    76: 'keyboard', 77: 'cell phone', 78: 'microwave', 79: 'oven',
    80: 'toaster', 81: 'sink', 82: 'refrigerator', 84: 'book',
    85: 'clock', 86: 'vase', 87: 'scissors', 88: 'teddy bear',
    89: 'hair drier', 90: 'toothbrush'
}

GLOBAL_CLASSES = [
    'aeroplane',
    'bicycle',
    'bird',
    'boat',
    'bottle',
    'bus',
    'car',
    'cat',
    'chair',
    'cow',
    'diningtable',
    'dog',
    'horse',
    'motorbike',
    'person',
    'pottedplant',
    'sheep',
    'sofa',
    'train',
    'tvmonitor',
    'backpack',
    'umbrella',
    'handbag',
    'tie',
    'suitcase',
    'truck',
    'traffic light',
    'fire hydrant',
    'stop sign',
    'parking meter',
    'bench',
    'bed',
    'toilet',
    'frisbee',
    'skis',
    'snowboard',
    'sports ball',
    'kite',
    'baseball bat',
    'baseball glove',
    'skateboard',
    'surfboard',
    'tennis racket',
    'wine glass',
    'cup',
    'fork',
    'knife',
    'spoon',
    'bowl',
    'banana',
    'apple',
    'sandwich',
    'orange',
    'broccoli',
    'carrot',
    'hot dog',
    'pizza',
    'donut',
    'cake',
    'tv',
    'laptop',
    'mouse',
    'remote',
    'keyboard',
    'cell phone',
    'microwave',
    'oven',
    'toaster',
    'sink',
    'refrigerator',
    'book',
    'clock',
    'vase',
    'scissors',
    'teddy bear',
    'hair drier',
    'toothbrush',
    'elephant',
    'bear',
    'zebra',
    'giraffe',
]

GLOBAL_CLASS_TO_ID = {name: idx for idx, name in enumerate(GLOBAL_CLASSES)}

VOC_NAME_TO_GLOBAL = {name: GLOBAL_CLASS_TO_ID[name] for name in VOC_CLASSES}

COCO_ID_TO_GLOBAL = {}
for coco_id, name in COCO_ID_TO_NAME.items():
    if name in GLOBAL_CLASS_TO_ID:
        COCO_ID_TO_GLOBAL[coco_id] = GLOBAL_CLASS_TO_ID[name]

TASK_NEW_GLOBAL_CATEGORIES = {
    1: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
    2: [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32],
    3: [33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58],
    4: [59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80]
}

TASK_GLOBAL_CATEGORIES_BASE = {
    1: [GLOBAL_CLASS_TO_ID[name] for name in VOC_CLASSES],
    2: [
        GLOBAL_CLASS_TO_ID['backpack'],
        GLOBAL_CLASS_TO_ID['umbrella'],
        GLOBAL_CLASS_TO_ID['handbag'],
        GLOBAL_CLASS_TO_ID['tie'],
        GLOBAL_CLASS_TO_ID['suitcase'],
        GLOBAL_CLASS_TO_ID['truck'],
        GLOBAL_CLASS_TO_ID['traffic light'],
        GLOBAL_CLASS_TO_ID['fire hydrant'],
        GLOBAL_CLASS_TO_ID['stop sign'],
        GLOBAL_CLASS_TO_ID['parking meter'],
        GLOBAL_CLASS_TO_ID['bench'],
        GLOBAL_CLASS_TO_ID['bed'],
        GLOBAL_CLASS_TO_ID['toilet'],
    ],
    3: [
        GLOBAL_CLASS_TO_ID['frisbee'],
        GLOBAL_CLASS_TO_ID['skis'],
        GLOBAL_CLASS_TO_ID['snowboard'],
        GLOBAL_CLASS_TO_ID['sports ball'],
        GLOBAL_CLASS_TO_ID['kite'],
        GLOBAL_CLASS_TO_ID['baseball bat'],
        GLOBAL_CLASS_TO_ID['baseball glove'],
        GLOBAL_CLASS_TO_ID['skateboard'],
        GLOBAL_CLASS_TO_ID['surfboard'],
        GLOBAL_CLASS_TO_ID['tennis racket'],
        GLOBAL_CLASS_TO_ID['wine glass'],
        GLOBAL_CLASS_TO_ID['cup'],
        GLOBAL_CLASS_TO_ID['fork'],
        GLOBAL_CLASS_TO_ID['knife'],
        GLOBAL_CLASS_TO_ID['spoon'],
        GLOBAL_CLASS_TO_ID['bowl'],
        GLOBAL_CLASS_TO_ID['banana'],
        GLOBAL_CLASS_TO_ID['apple'],
        GLOBAL_CLASS_TO_ID['sandwich'],
        GLOBAL_CLASS_TO_ID['orange'],
        GLOBAL_CLASS_TO_ID['broccoli'],
        GLOBAL_CLASS_TO_ID['carrot'],
        GLOBAL_CLASS_TO_ID['hot dog'],
        GLOBAL_CLASS_TO_ID['pizza'],
        GLOBAL_CLASS_TO_ID['donut'],
        GLOBAL_CLASS_TO_ID['cake'],
    ],
    4: [
        GLOBAL_CLASS_TO_ID['tv'],
        GLOBAL_CLASS_TO_ID['laptop'],
        GLOBAL_CLASS_TO_ID['mouse'],
        GLOBAL_CLASS_TO_ID['remote'],
        GLOBAL_CLASS_TO_ID['keyboard'],
        GLOBAL_CLASS_TO_ID['cell phone'],
        GLOBAL_CLASS_TO_ID['microwave'],
        GLOBAL_CLASS_TO_ID['oven'],
        GLOBAL_CLASS_TO_ID['toaster'],
        GLOBAL_CLASS_TO_ID['sink'],
        GLOBAL_CLASS_TO_ID['refrigerator'],
        GLOBAL_CLASS_TO_ID['book'],
        GLOBAL_CLASS_TO_ID['clock'],
        GLOBAL_CLASS_TO_ID['vase'],
        GLOBAL_CLASS_TO_ID['scissors'],
        GLOBAL_CLASS_TO_ID['teddy bear'],
        GLOBAL_CLASS_TO_ID['hair drier'],
        GLOBAL_CLASS_TO_ID['toothbrush'],
        GLOBAL_CLASS_TO_ID['elephant'],
        GLOBAL_CLASS_TO_ID['bear'],
        GLOBAL_CLASS_TO_ID['zebra'],
        GLOBAL_CLASS_TO_ID['giraffe'],
    ],
}

TASK_GLOBAL_CATEGORIES = {}
for t_id in range(1, 5):
    categories = list(TASK_GLOBAL_CATEGORIES_BASE[t_id])
    for prev_task in range(1, t_id):
        for cat in TASK_GLOBAL_CATEGORIES_BASE[prev_task]:
            if cat not in categories:
                categories.append(cat)
    TASK_GLOBAL_CATEGORIES[t_id] = categories

M_OWODB_TASK_CLASSES = {
    1: VOC_CLASSES,
    2: ['truck',
        'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
        'backpack', 'umbrella', 'handbag', 'tie', 'suitcase',
        'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
        'elephant', 'bear', 'zebra', 'giraffe'],
    3: ['frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
        'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
        'banana', 'apple', 'sandwich', 'orange', 'broccoli',
        'carrot', 'hot dog', 'pizza', 'donut', 'cake'],
    4: ['laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
        'book', 'clock', 'vase', 'scissors', 'teddy bear',
        'hair drier', 'toothbrush', 'wine glass', 'cup', 'fork',
        'knife', 'spoon', 'bowl', 'bed', 'toilet'],
}
M_OWODB_ALL_KNOWN = []
for t in range(1, 5):
    M_OWODB_ALL_KNOWN.extend(M_OWODB_TASK_CLASSES[t])

M_OWODB_COCO_ID_TO_GLOBAL = {}
VOC_TO_COCO_NAME_MAP = {
    'aeroplane': 'airplane', 'motorbike': 'motorcycle',
    'diningtable': 'dining table', 'pottedplant': 'potted plant',
    'sofa': 'couch', 'tvmonitor': 'tv'
}
M_OWODB_EXTRA_UNKNOWN_COCO_IDS = set()
for coco_id, coco_name in COCO_ID_TO_NAME.items():
    if coco_name in M_OWODB_ALL_KNOWN:
        M_OWODB_COCO_ID_TO_GLOBAL[coco_id] = M_OWODB_ALL_KNOWN.index(coco_name)
    else:
        for voc_name, mapped_name in VOC_TO_COCO_NAME_MAP.items():
            if mapped_name == coco_name and voc_name in M_OWODB_ALL_KNOWN:
                M_OWODB_COCO_ID_TO_GLOBAL[coco_id] = M_OWODB_ALL_KNOWN.index(voc_name)

S_OWODB_TASK_CLASSES = {
    1: ['person', 'bicycle', 'car', 'motorcycle', 'airplane',
        'bus', 'train', 'truck', 'boat', 'bird',
        'cat', 'dog', 'horse', 'sheep', 'cow',
        'elephant', 'bear', 'zebra', 'giraffe'],
    2: ['traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
        'backpack', 'umbrella', 'handbag', 'tie', 'suitcase',
        'microwave', 'oven', 'toaster', 'refrigerator', 'sink',
        'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet'],
    3: ['frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
        'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
        'banana', 'apple', 'sandwich', 'orange', 'broccoli',
        'carrot', 'hot dog', 'pizza', 'donut', 'cake'],
    4: ['tv', 'laptop', 'mouse', 'remote', 'keyboard',
        'cell phone', 'book', 'clock', 'vase', 'scissors',
        'teddy bear', 'hair drier', 'toothbrush', 'bottle', 'wine glass',
        'cup', 'fork', 'knife', 'spoon', 'bowl'],
}
S_OWODB_ALL_KNOWN = []
for t in range(1, 5):
    S_OWODB_ALL_KNOWN.extend(S_OWODB_TASK_CLASSES[t])

S_OWODB_NAME_TO_GLOBAL = {name: idx for idx, name in enumerate(S_OWODB_ALL_KNOWN)}

S_OWODB_COCO_ID_TO_GLOBAL = {}
for coco_id, name in COCO_ID_TO_NAME.items():
    if name in S_OWODB_ALL_KNOWN:
        S_OWODB_COCO_ID_TO_GLOBAL[coco_id] = S_OWODB_ALL_KNOWN.index(name)


def _build_owodb_task_categories(task_classes_dict, all_known):
    """构建某 benchmark 下每个 task 的已知类别全局索引列表（含继承）"""
    mapping = {}
    for t_id in range(1, 5):
        cats = list(task_classes_dict[t_id])
        for prev in range(1, t_id):
            for c in task_classes_dict[prev]:
                if c not in cats:
                    cats.append(c)
        mapping[t_id] = [all_known.index(c) for c in cats]
    return mapping


M_OWODB_TASK_GLOBAL_CATEGORIES = _build_owodb_task_categories(M_OWODB_TASK_CLASSES, M_OWODB_ALL_KNOWN)
S_OWODB_TASK_GLOBAL_CATEGORIES = _build_owodb_task_categories(S_OWODB_TASK_CLASSES, S_OWODB_ALL_KNOWN)

M_OWODB_TASK_DATASET_MAP = {1: 'voc', 2: 'coco', 3: 'coco', 4: 'coco'}
S_OWODB_TASK_DATASET_MAP = {1: 'coco', 2: 'coco', 3: 'coco', 4: 'coco'}


class Config:

    _PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    COCO_ROOT = os.path.join(_PROJECT_ROOT, "datasets_coco_voc", "coco")
    COCO_TRAIN_IMAGE_DIR = os.path.join(COCO_ROOT, "images", "train")
    COCO_TRAIN_ANNO_DIR = os.path.join(COCO_ROOT, "annotations", "train")
    COCO_TEST_IMAGE_DIR = os.path.join(COCO_ROOT, "images", "val")
    COCO_TEST_ANNO_DIR = os.path.join(COCO_ROOT, "annotations", "val")

    VOC_ROOT = os.path.join(_PROJECT_ROOT, "datasets_coco_voc", "VOC07+12")
    VOC_TRAIN_IMAGE_DIR = os.path.join(VOC_ROOT, "JPEGImages")
    VOC_TRAIN_ANNO_DIR = os.path.join(VOC_ROOT, "Annotations")
    VOC_TEST_IMAGE_DIR = os.path.join(VOC_ROOT, "test", "JPEGImages")
    VOC_TEST_ANNO_DIR = os.path.join(VOC_ROOT, "test", "Annotations")

    DEFAULT_DATASET = 'voc'

    TASK_DATASET_MAP_CUSTOM = {
        1: 'voc',
        2: 'coco',
        3: 'coco',
        4: 'coco',
    }
    TASK_DATASET_MAP = TASK_DATASET_MAP_CUSTOM

    DATASET_BENCHMARK = 'm-owodb'
    VALID_BENCHMARKS = ['custom', 'm-owodb', 's-owodb']

    @classmethod
    def get_dataset_for_task(cls, task_id):
        """根据任务ID获取对应的数据集类型"""
        return cls.TASK_DATASET_MAP.get(task_id, cls.DEFAULT_DATASET)

    @classmethod
    def set_benchmark(cls, benchmark_name):
        """切换数据集 Benchmark：'custom' / 'm-owodb' / 's-owodb'。"""
        if benchmark_name not in cls.VALID_BENCHMARKS:
            raise ValueError(
                f"Invalid benchmark '{benchmark_name}'. "
                f"Choose from {cls.VALID_BENCHMARKS}"
            )
        cls.DATASET_BENCHMARK = benchmark_name
        if benchmark_name == 'custom':
            cls.TASK_DATASET_MAP = cls.TASK_DATASET_MAP_CUSTOM
        elif benchmark_name == 'm-owodb':
            cls.TASK_DATASET_MAP = M_OWODB_TASK_DATASET_MAP
        elif benchmark_name == 's-owodb':
            cls.TASK_DATASET_MAP = S_OWODB_TASK_DATASET_MAP
        print(f"[Config] Dataset benchmark switched to: {benchmark_name}")

    @classmethod
    def get_benchmark(cls):
        """返回当前 benchmark 名称"""
        return cls.DATASET_BENCHMARK

    @classmethod
    def get_task_categories(cls, task_id):
        """根据当前 benchmark 获取指定 task 的已知类别全局索引列表（含继承）。

        这是数据加载和评估的核心接口。
        """
        bm = cls.DATASET_BENCHMARK
        if bm == 'custom':
            return list(TASK_GLOBAL_CATEGORIES.get(task_id, []))
        elif bm == 'm-owodb':
            return list(M_OWODB_TASK_GLOBAL_CATEGORIES.get(task_id, []))
        elif bm == 's-owodb':
            return list(S_OWODB_TASK_GLOBAL_CATEGORIES.get(task_id, []))
        return []

    @classmethod
    def get_task_new_categories(cls, task_id):
        """获取指定 task 新增的类别全局索引列表（不含继承）"""
        bm = cls.DATASET_BENCHMARK
        if bm == 'custom':
            return list(TASK_NEW_GLOBAL_CATEGORIES.get(task_id, []))
        elif bm == 'm-owodb':
            return [M_OWODB_ALL_KNOWN.index(name) for name in M_OWODB_TASK_CLASSES.get(task_id, [])]
        elif bm == 's-owodb':
            return [S_OWODB_ALL_KNOWN.index(name) for name in S_OWODB_TASK_CLASSES.get(task_id, [])]
        return []

    @classmethod
    def get_task_class_names(cls, task_id):
        """获取指定 task 已知的类别名称列表（含继承）"""
        bm = cls.DATASET_BENCHMARK
        if bm == 'custom':
            indices = cls.get_task_categories(task_id)
            return [GLOBAL_CLASSES[i] for i in indices]
        elif bm == 'm-owodb':
            return list(M_OWODB_TASK_CLASSES.get(task_id, []))
        elif bm == 's-owodb':
            return list(S_OWODB_TASK_CLASSES.get(task_id, []))
        return []

    @classmethod
    def get_num_known_classes(cls):
        """获取当前 benchmark 下的已知类别总数"""
        bm = cls.DATASET_BENCHMARK
        if bm == 'custom':
            return len(GLOBAL_CLASSES)
        elif bm == 'm-owodb':
            return len(M_OWODB_ALL_KNOWN)
        elif bm == 's-owodb':
            return len(S_OWODB_ALL_KNOWN)
        return 0

    @classmethod
    def get_name_to_global(cls):
        """获取类别名称 → 全局索引的映射"""
        bm = cls.DATASET_BENCHMARK
        if bm == 'custom':
            return GLOBAL_CLASS_TO_ID
        elif bm == 'm-owodb':
            return {name: idx for idx, name in enumerate(M_OWODB_ALL_KNOWN)}
        elif bm == 's-owodb':
            return S_OWODB_NAME_TO_GLOBAL
        return {}

    @classmethod
    def get_coco_id_to_global(cls):
        """获取 COCO ID → 全局索引的映射"""
        bm = cls.DATASET_BENCHMARK
        if bm == 'custom':
            return COCO_ID_TO_GLOBAL
        elif bm == 'm-owodb':
            return M_OWODB_COCO_ID_TO_GLOBAL
        elif bm == 's-owodb':
            return S_OWODB_COCO_ID_TO_GLOBAL
        return {}

    @classmethod
    def get_extra_unknown_coco_ids(cls):
        """获取额外的未知 COCO ID（仅 M-OWODB 有意义）"""
        if cls.DATASET_BENCHMARK == 'm-owodb':
            return list(M_OWODB_EXTRA_UNKNOWN_COCO_IDS)
        return []

    BACKBONE = 'dinov2_vitl14'
    FEATURE_DIM_MAP = {
        'vgg16': 512, 'resnet50': 2048,
        'vit_b_16': 768, 'vit_l_16': 1024, 'swin_v2_s': 768,
        'dinov2_vits14': 384, 'dinov2_vitb14': 768,
        'dinov2_vitl14': 1024, 'dinov2_vitg14': 1536,
    }
    IMAGE_SIZE = 600

    @classmethod
    def feature_dim(cls):
        return cls.FEATURE_DIM_MAP.get(cls.BACKBONE, 512)

    SAM2_CONFIG = "configs/sam2/sam2_hiera_l.yaml"
    SAM2_CKPT_PATH = "weights/sam2_hiera_large.pt"
    SAM2_POINTS_PER_SIDE = 32
    SAM2_POINTS_PER_BATCH = 64
    SAM2_AMG_BF16_GENERATE = False
    SAM2_IOU_THRESH = 0.50
    SAM2_STABILITY_THRESH = 0.70
    SAM2_MIN_MASK_AREA = 100
    SAM2_CROP_N_LAYERS = 1
    SAM2_SPWO_ENABLE = True
    SAM2_SPWO_POINTS_PER_SIDE = 32
    SAM2_SPWO_IOU_THRESH = 0.40
    SAM2_SPWO_MIN_AREA = 100
    SPWO_REDECODE_LOWCONF = True
    SPWO_REDECODE_IOU_RANGE = (0.30, 0.70)
    SPWO_REDECODE_MIN_AREA_RATIO = 0.03
    KNOWN_MASK_ERODE_K = 2
    LAMBDA_KNOWN_BG_PUSH = 0.5
    KNOWN_BG_PUSH_MARGIN = 0.3
    KNOWN_BG_PUSH_WARMUP = 500
    KNOWN_MIN_GT_MASK_IOU = 0.5
    SAM2_SPWO_NMS_THRESH = 0.7
    SAM2_USE_SAM2_FEAT = True
    SAM2_FEAT_DIM = 256
    SAM2_FEAT_PROJ_HIDDEN = 512
    SAM2_MASK_CACHE_DIR = 'cache/sam2_mask_cache'
    DINO_FEAT_CACHE_DIR = 'cache/dino_pooled_cache'
    SAM2_MAX_MASKS = 100
    INFER_CROP_BATCH = 16
    SAM2_INFER_REGEN_MASKS = True
    MASK_HIERARCHY_SUPPRESS = True
    MASK_CONTAIN_THRESH = 0.8
    MASK_AREA_RATIO_THRESH = 0.5
    MASK_SUPPRESSOR_AREA_RATIO = 0.5
    SAM2_GT_PROMPT_ENABLE = True
    SAM2_AUTO_TASK1_ENABLE = False
    SAM2_PART_IN_GT_THRESH = 0.8
    SAM2_UNKNOWN_IOU_THRESH = 0.85
    SAM2_UNKNOWN_MIN_AREA = 400
    SAM2_UNKNOWN_MAX_AREA_RATIO = 0.95

    SAM2_ENABLE_MERGE = False
    SAM2_MERGE_RELAREA_ENABLE = False
    SAM2_MERGE_BBOX_IOU_THRESH = 0.5
    SAM2_MERGE_MIN_AREA = 100
    SAM2_MERGE_MAX_MASKS = 100
    SAM2_MERGE_SMALL_AREA_RATIO = 0.05
    SAM2_MERGE_CONTAINMENT_THRESH = 0.7
    SAM2_MERGE_MASK_IOU_THRESH = 0.3
    SAM2_MERGE_MAX_ITERATIONS = 3
    SAM2_BG_FILTER_AREA_THRESH = 0.6
    SAM2_BG_FILTER_BOUNDARY_THRESH = 3

    SAM2_ENABLE_SEMANTIC_HOLISTIC = False
    SAM2_HOLISTIC_TAU = 0.0
    SAM2_HOLISTIC_MAX_DEPTH = 3
    SAM2_HOLISTIC_MIN_AREA_RATIO = 0.005

    AMG_STRIP_SPAN_AR = 6.0
    AMG_STRIP_SPAN = 0.5
    AMG_STRIP_THIN_AR = 8.0
    AMG_STRIP_THIN_SIDE = 24.0
    AMG_STRIP_FILL_AR = 6.0
    AMG_STRIP_FILL = 0.4

    AMG_LARGE_AREA_RATIO = 0.12
    AMG_LARGE_MIN_EDGE = 3

    AMG_FRAG_REL_AREA = 0.25
    AMG_FRAG_CONTAIN = 0.5
    AMG_FRAG_MAX_ITER = 2

    AMG_SEM_BG_T = 0.45

    AMG_SMALL_REDUNDANT_COVER = 0.9
    AMG_SMALL_REDUNDANT_RATIO = 0.6
    AMG_SMALL_EDGE_SLIVER = 5

    SPLIT_SADDLE_DEPTH = 0.25
    SPLIT_DIST_REL = 0.6
    SPLIT_AMP_REL = 0.65
    SPLIT_MIN_RATIO = 0.30
    SPLIT_MIN_AREA_RATIO = 0.005

    OCC_RATIO = 4.0
    OCC_DLAB = 14.0
    OCC_COS = 0.88
    OCC_GAP_REL = 2.0
    OCC_GAP_ABS = 30.0
    OCC_OCC = 0.45
    OCC_FILL = 0.55
    OCC_MIN_AREA = 0.003

    BOXTREE_CONT = 0.90
    BOXTREE_RATIO = 0.50
    BOXTREE_MIN_KIDS = 2
    BOXTREE_KID_AREA = 0.015
    BOXTREE_KID_OBJ = 0.05
    BOXTREE_REGION_AREA = 0.08
    BOXTREE_REGION_AR = 2.0
    BOXTREE_SPARSE = 0.25
    BOXTREE_PAIR_IOU = 0.25
    BOXTREE_PAIR_DSC = 0.30

    DINOV2_MODEL = 'dinov2_vitl14'
    PROJECTION_DIM = 512
    USE_PROJECTION = True
    CROP_SIZE = 224
    FEATURE_POOLING = 'mask_mean'
    ATTN_HEADS = 8
    PROJ_HIDDEN_DIMS = [2048, 1024]
    PROJ_HIDDEN_DIM = 512
    MASK_WEIGHTED_ATTN = True
    MASK_WEIGHTS_BINARY = True
    MASK_WEIGHTS_THRESH = 0.5
    DUAL_SCALE_FEATURE = False

    DINOV2_UNFREEZE_LAST_N_BLOCKS = 0
    DINOV2_UNFREEZE_LR_SCALE = 0.1
    DINOV2_UNFREEZE_WD_SCALE = 0.1

    GT_IOU_MATCH_THRESH = 0.5

    MIN_NU_SAMPLES = 50
    MIN_KNOWN_SAMPLES = 5
    UNKNOWN_PROTO_ENABLE = True
    UNKNOWN_NEW_PROTO_THRESHOLD = 0.50
    UNKNOWN_PROTO_ENABLE_TASK1 = False
    UNKNOWN_PROTO_RESET_AT_TASK_START = [2]
    FLUSH_KNOWN_INTERVAL = 50
    KNOWN_BUFFER_QUALITY_MIN = 0.85
    UNKNOWN_K_MAX = 64
    UNKNOWN_SAVE_ENABLE = True
    UNKNOWN_SAVE_TASK = 2
    SACD_N_BOOTSTRAP = 4
    SACD_N_RUNS = 3
    SACD_MIN_SAMPLES = 20
    UNKNOWN_PRE_FILTER = False
    SACD_PRE_KNOWN_SIM = 0.99
    SACD_PRE_BG_SIM = 0.99
    SACD_PRE_BG_MARGIN = 0.0
    SACD_SCAN_MAX_SAMPLES = 512
    SACD_NORM_SPACE = 'l2'
    SACD_PERIODIC_RECLUSTER = True
    SACD_RECLUSTER_EVERY_FLUSHES = 1
    SACD_RECLUSTER_MIN_GAIN = 1
    SACD_MIN_CLUSTER_SIZE = 5
    SACD_FORCE_K = -1
    UNKNOWN_MERGE_SIM = 0.90
    UK_DEDUP_SIM = 0.90
    BG_DEDUP_SIM = 0.90
    UNKNOWN_BUFFER_MIN_SCORE = 0.50
    UNKNOWN_BUFFER_DEDUP_ENABLE = False
    UNKNOWN_BUFFER_DEDUP_SIM = 0.98
    UNKNOWN_BUFFER_MAX = 1024
    UNKNOWN_BUFFER_MAX_CONF = 1.0
    UNKNOWN_DEBUG_STATS = True
    UNKNOWN_CLUSTER_MIN_MEAN_SCORE = 0.55
    UNKNOWN_CLUSTER_MIN_COMPACT = 0.15
    UNKNOWN_CLUSTER_MAX_KNOWN_SIM = 0.90
    UNKNOWN_CLUSTER_NMS_SIM = 0.90
    UNKNOWN_INCREMENTAL_ENABLE = True
    UNKNOWN_ASSIGN_SIM = 0.80
    UNKNOWN_LINK_SIM = 0.72
    UNKNOWN_LINK_TOPK = 3
    UNKNOWN_LINK_FLOOR = 0.55
    UNKNOWN_INCREMENTAL_MIN_SUPPORT = 8
    UNKNOWN_PENDING_MAX = 512
    UNKNOWN_RECURRENCE_ENABLE = True
    UNKNOWN_RECURRENCE_LINK = 0.50
    UNKNOWN_RECURRENCE_MIN_COUNT = 2
    UNKNOWN_RECURRENCE_MIN_WINDOWS = 2
    UNKNOWN_RECURRENCE_TENTATIVE_MAX = 8
    UNKNOWN_TENTATIVE_LOWCONF_COUNT = 8
    UNKNOWN_DUMP_DIR = ""
    LAMBDA_UK_SEP = 0.5
    UK_SEP_TAU = 0.85
    UK_SEP_WARMUP = 300
    LAMBDA_UPROTO = 0.5
    UPROTO_TAU = 0.10
    UPROTO_MIN_SIM = 0.50
    UPROTO_WARMUP = 500
    CORE_SIM_THRESHOLD = 0.3
    BG_PROTO_ENABLE = True
    BG_SAMPLE_MIN_AREA_RATIO = 0.15
    BG_SAMPLE_IOU_THRESH = 0.1
    BG_LOWSCORE_FLOOR = 0.3
    BG_EDGE_ENABLE = True
    BG_EDGE_SIZE = 0.22
    BG_EDGE_N_POINTS = 5
    BG_EDGE_SIM_THRESH = 0.70
    BG_EDGE_GT_IOU = 0.2
    BG_EDGE_KNOWN_MAX_SIM = 0.60
    BG_COMPLEMENT_ENABLE = True
    BG_COMPLEMENT_GRID = 4
    BG_COMPLEMENT_MIN_FRAC = 0.6
    BG_COMPLEMENT_MAX_SAMPLES = 8
    BG_FROM_FILTER_INDEPENDENT = True
    BG_GRID_ENABLE = False
    BG_GRID_ONLY_NO_AUTO = True
    BG_GRID_ROWS = 3
    BG_GRID_COLS = 3
    BG_GRID_SIZE = 0.30
    BG_GRID_MIN_AREA_RATIO = 0.05
    BG_GRID_MAX_AREA_RATIO = 0.85
    BG_GRID_BG_FRAC = 0.30
    BG_GRID_MAX_PER_IMG = 4
    BG_REJECT_SIM = 0.75
    BG_ASSIGN_TH = 0.5
    BG_PROTO_WARMUP = 100
    BG_BUFFER_MAX = 2048
    SCENE_BAND_ENABLE = True
    SCENE_BAND_RATIO = 0.9
    SCENE_BAND_KNOWN_MAX = 0.75
    SCENE_BAND_BG_MIN = -1.0
    BG_NUM_PROTO = 8
    BG_NEW_MODE_SIM = 0.5
    BG_NEW_MODE_MIN_SUPPORT = 10
    BG_UNKNOWN_DISAMBIG_SIM = 0.6
    BG_KNOWN_GUARD_SIM = 0.6
    BG_MERGE_SIM = 0.85
    BG_CLUSTER_MIN_SIM = 0.2
    BG_FROM_FILTERED_ENABLE = True
    BG_FILTERED_MIN_AREA_RATIO = 0.05
    BG_FILTERED_MAX_SCORE = 1.01
    SAM2_BG_FILTERED_TASK1_ENABLE = True
    BG_GT_NEG_ENABLE = True
    BG_GT_NEG_MAX_PER_IMG = 4
    BG_GT_NEG_IOU_THRESH = 0.2
    PROPOSAL_NMS_THRESH = 0.7
    ROUTER = 'margin'
    ROUTER_MARGIN_KU = -0.02
    ROUTER_MARGIN_BG = 0.05
    ROUTER_FLOOR = 0.2
    ROUTER_KNOWN_FLOOR = None
    ROUTER_UNKNOWN_BIAS = 0.0
    ROUTER_UNKNOWN_FLOOR = 0.70
    ROUTER_KNOWN_ABS = 0.65
    ROUTER_USE_AUX_CONF = False
    ROUTER_AUX_CLASS = False
    AUX_KNOWN_CONF = 0.50
    AUX_DEMOTE_KNOWN = False
    ROUTER_CONF_PENALTY = 0.0
    ROUTER_NOVEL_CONF = 0.0
    ROUTER_NOVEL_DET = 0.60
    ROUTER_KNOWN_MARGIN = 0.0
    PROPOSAL_EDGE_FRAG_AREA_RATIO = 0.05
    PROPOSAL_EDGE_FRAG_CONTACTS = 1
    CALIB_ASPECT_1 = 3.0
    CALIB_ASPECT_PENALTY_1 = 0.7
    CALIB_ASPECT_2 = 5.0
    CALIB_ASPECT_PENALTY_2 = 0.5
    CALIB_TINY_AREA_RATIO = 0.01
    CALIB_TINY_PENALTY = 0.7
    CALIB_SMALL_AREA_RATIO = 0.05
    CALIB_EDGE_PENALTY = 0.6
    KNOWN_SIM_THRESH = 0.7
    UNKNOWN_SIM_THRESH = 0.6
    BG_SIM_THRESH = 0.45
    BG_COMPETITIVE_MARGIN = 0.15
    NEW_UNKNOWN_SIM_THRESH = 0.6
    TRAIN_HARD_ROUTE_UNKNOWN = True
    TASK_START_UK_RECONCILE = True
    TASK_START_UK_RECONCILE_SIM = 0.8
    PROTO_PER_CLASS_K = 5
    USE_DECOUPLED_PROTO = True
    DECOUPLED_EMA_ALPHA = 0.02
    LAMBDA_CONSISTENCY = 0.5
    LAMBDA_QP_CONTRAST = 0.0
    LAMBDA_PULL_TOWARD = 0.0
    LAMBDA_PROTO_FEAT_ALIGN = 0.0
    LAMBDA_CLS = 0.0
    LAMBDA_AUX_CLS = 1.0
    CLS_TEMPERATURE = 0.1

    OBJ_HEAD_ENABLE = True
    OBJ_HEAD_HIDDEN = 256
    OBJ_HEAD_DROPOUT = 0.1
    OBJ_HEAD_PRETRAIN = ""
    LAMBDA_OBJ = 0.3
    OBJ_WARMUP_STEPS = 500
    OBJ_TAU = 0.3
    OBJ_POS_WEIGHT = 5.0
    OBJ_AUTO_TASK1_ENABLE = False
    OBJ_NEG_POS_RATIO = 4.0
    OBJ_HARD_NEG = True
    THINGNESS_ENABLE = True
    THINGNESS_PRETRAIN = "checkpoints/thingness_prior_v4_dual_mlp.pt"
    THINGNESS_TAU = 0.70
    THINGNESS_TASKS = [1, 2, 3, 4]
    THINGNESS_INFER = True
    BG_SUPPRESS_ENABLE = True
    BG_SUPPRESS_AREA_MAX = 0.80
    BG_SUPPRESS_ASPECT_MAX = 20.0
    BG_SUPPRESS_FILL_MIN = 0.06

    GMM_SOFT_ASSIGNMENT = True
    SOFT_ASSIGNMENT_WARMUP_STEPS = 200
    PROTO_ATTRACT_STEP = 0.2
    USE_MAHALANOBIS_SIM = False
    BG_RESIDUALIZE_KNOWN = False
    SUPPORT_TOP_K = 5
    PROTO_USE_NN_SAMPLE = True
    REFRESH_PROTO_AT_TASK_END = True
    UNKNOWN_CLUSTER_MIN_SIM = 0.5

    LAMBDA_PUSH = 0.5
    LAMBDA_PRESERVE = 0.5
    LAMBDA_MMD_PRESERVE = 0.0
    TAU_PUSH = 7.0
    TAU_SUPCON = 0.3
    SYMMETRIC_SUPCON = True
    LAMBDA_SUPCON_PUSH = 2.0
    LAMBDA_SUPCON_PULL = 1.0
    MMD_SIGMA = 0.2
    PSEUDO_CONTRAST_MAX_K = 8
    KNOWN_BG_CONTRAST = True
    LAMBDA_KBG = 0.1
    LAMBDA_SUPCON = 1.0
    LAMBDA_ORTHO = 0.05
    LAMBDA_INV_PUSH_AWAY = 0.1
    INV_PUSH_TOP_K = 3
    INV_PUSH_WARMUP_STEPS = 500
    LAMBDA_CONFLICT_PUSH = 1.0
    CONFLICT_COS_THRESH = 0.85
    CONFLICT_MARGIN_NEG = 0.3
    CONFLICT_MARGIN_POS = 0.7
    CONFLICT_ANCHOR_LAMBDA = 0.5
    CONFLICT_WARMUP_STEPS = 1000
    CONFLICT_REFRESH_STEPS = 200
    LAMBDA_ATT_ENT = 1.0
    USE_CLASS_BALANCE = True
    CLASS_BALANCE_POWER = 0.5
    CLASS_BALANCE_EMA = 0.99

    EPOCHS_PER_TASK = 20
    SYNC_EVERY_N_STEPS = 0
    BATCH_SIZE = 16
    LR = 3e-4
    WEIGHT_DECAY = 0.0
    GRAD_CLIP_NORM = 10.0
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


    KNOWN_GT_HARD_ASSIGN = True
    KNOWN_GT_QUALITY_MIN = 0.8
    KNOWN_SCORE_GATE = True
    KNOWN_SCORE_MARGIN = 0.1
    KNOWN_SCORE_TAU = 0.3
    KNOWN_SCORE_WARMUP = 200
    UNKNOWN_CLUSTER_MAX_BG_SIM = 0.90
    UNKNOWN_BUFFER_MAX_GT_IOU = 0.5
    UNKNOWN_BUFFER_GT_GATE = False
    UNKNOWN_BUFFER_BG_GATE = True
    UNKNOWN_BUFFER_BG_SIM = 0.85
    UNKNOWN_MIN_SAMPLES = 5

    BG_OBJ_THRESH = 6.6
    BG_OBJ_MIN_RATIO = 0.01
    BG_OBJ_MAX_RATIO = 0.45
    BG_OBJ_STRONG_MIN = 0.4
    BG_OBJ_SPAN_RATIO = 0.5
    BG_OBJ_SPAN_AR = 6.0
    BG_OBJ_THIN_AR = 8.0
    BG_OBJ_THIN_SIDE = 24.0
    BG_OBJ_AREA_WEIGHT = 0.5
    BG_OBJ_EG_WEIGHT = 1.0
    BG_INNER_STD_MAX = 55.0
    BG_INNER_HI_MAX = 0.10
    BG_INNER_GRAD_TAU = 80.0
    BG_CONTAIN_THR = 0.85
    BG_CONTAIN_AREA = 1.3
    BG_CONTAIN_SIM_MIN = 0.7
    BG_CONTAIN_FREE_MAX = 0.15

    FEAT_CHUNK = 64
    SAM2_PROMPT_UNION = False
    SAM2_USE_SUPERPIXEL_PROMPTS = False
    SAM2_SUPERPIXEL_NUM = 600
    SAM2_SUPERPIXEL_ITER = 5
    SAM2_SUPERPIXEL_LEVELS = 4
    SAM2_SUPERPIXEL_PRIOR = 2
    SAM2_SUPERPIXEL_HIST_BINS = 5
    SAM2_USE_SS_PROMPTS = False
    SAM2_SS_MAX_BOXES = 1200
    SAM2_SS_MIN_AREA = 100
    SAM2_SS_SCORE_THRESH = 0.5
    SAM2_SS_BATCH = 32
    SAM2_USE_DENSE_OBJ_PROMPTS = False
    SAM2_DENSE_OBJ_CKPT = ''
    SAM2_DENSE_OBJ_SCORE = 0.1
    SAM2_DENSE_OBJ_TOPK = 200
    SAM2_INDEPENDENT_IOU_THRESH = 0.85
    SAM2_MERGE_AREA_RATIO = 0.4
    SAM2_MERGE_SCORE_SLACK = 0.02
    SAM2_MERGE_DEBUG_OUT = ''
    PART_STRICT_AREA_RATIO = 0.4

    ROUTER_OPEN_NOVELTY_ENABLE = False
    ROUTER_OPEN_SIM_MAX = 0.65
    ROUTER_OPEN_AUX_MAX = 0.20
    ROUTER_OPEN_DET_MIN = 0.60
    ROUTER_KNOWN_SIM = 0.65
    ROUTER_KNOWN_AUX_CONF = 0.50
    ROUTER_KNOWN_DET = 0.50
    ROUTER_OLD_CLASS_CEIL = 20
    ROUTER_OLD_MARGIN_MIN = 0.15
    ROUTER_UPGRADE_SIM = 0.75
    ROUTER_EUS_ENABLE = False

    EUS_HEAD_PATH = ''
    EUS_PROJ_PATH = ''
    EUS_TAU = -0.4
    EUS_OBJ_MAX = 0.9
    EUS_NEW_CLASS_SIM_MIN = 0.75
    EUS_OLD_CLASS_IMMUNE_BELOW = -1

    PROTO_CENTER_SIM = False
    PROTO_DECORR = False
    TAU_PUSH_AWAY = 7.0
    LAMBDA_PC_BG = 1.0
    AUX_NUM_CLASSES = 20
    INFER_UNKNOWN_OBJ_THRESH = 0.0
    INFER_KNOWN_OBJ_THRESH = 0.0

    DUMP_FEATS_DIR = ''
    DUMP_FEATS_TAG = 'x'


config = Config()
