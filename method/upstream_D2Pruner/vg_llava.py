import argparse
import itertools
import json
import os
import random
import re
import time
from functools import partial

import torch
from utils import build_transform


from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.model.builder import load_pretrained_model
from llava.mm_utils import get_model_name_from_path
from llava.eval.run_llava import eval_model
from llava.conversation import conv_templates, SeparatorStyle
from llava.mm_utils import process_images, tokenizer_image_token

from PIL import Image
from torchvision.ops.boxes import box_area
from tqdm import tqdm
import d2pruner

ds_collections = {
    'refcoco_val': '/path/to/datasets/refcoco/refcoco_val.jsonl',
    'refcoco_testA': '/path/to/datasets/refcoco/refcoco_testA.jsonl',
    'refcoco_testB': '/path/to/datasets/refcoco/refcoco_testB.jsonl',
    'refcoco+_val': '/path/to/datasets/refcoco/refcoco+_val.jsonl',
    'refcoco+_testA': '/path/to/datasets/refcoco/refcoco+_testA.jsonl',
    'refcoco+_testB': '/path/to/datasets/refcoco/refcoco+_testB.jsonl',
    'refcocog_val': '/path/to/datasets/refcoco/refcocog_val.jsonl',
    'refcocog_test': '/path/to/datasets/refcoco/refcocog_test.jsonl',
}


def box_iou(boxes1, boxes2):
    area1 = box_area(boxes1)
    area2 = box_area(boxes2)

    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])  # [N,M,2]
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])  # [N,M,2]

    wh = (rb - lt).clamp(min=0)  # [N,M,2]
    inter = wh[:, :, 0] * wh[:, :, 1]  # [N,M]

    union = area1[:, None] + area2 - inter

    iou = inter / union
    return iou, union


def collate_fn(batches, tokenizer):
    # pixel_values = torch.cat([_['pixel_values'] for _ in batches], dim=0)
    images = [_['image'] for _ in batches]
    texts = [_['text'] for _ in batches]
    bboxes = [_['bbox'] for _ in batches]
    hws = [_['hw'] for _ in batches]
    return images, texts, bboxes, hws
    # return pixel_values, texts, bboxes, hws


class RefCOCODataset(torch.utils.data.Dataset):

    def __init__(self, test, prompt, input_size=224, dynamic_image_size=False,
                 use_thumbnail=False, max_num=6):
        self.datas = open(test).readlines()
        self.prompt = prompt
        self.input_size = input_size
        self.dynamic_image_size = dynamic_image_size
        self.use_thumbnail = use_thumbnail
        self.max_num = max_num
        self.transform = build_transform(is_train=False, input_size=input_size)

    def __len__(self):
        return len(self.datas)

    def __getitem__(self, idx):
        data = json.loads(self.datas[idx].strip())
        image = data['image']
        text = data['sent']
        bbox = data['bbox']

        w, h = data['width'], data['height']
        image_path=image.replace("data/coco", "/path/to/datasets")
        image = Image.open(image_path).convert('RGB')
        image = image.resize((self.input_size, self.input_size))

        return {
            'text': self.prompt.format(text),
            # 'pixel_values': pixel_values,
            'image': image,
            'bbox': bbox,
            'hw': (h, w),
        }



# Assuming necessary imports are present for dataset and other dependencies

class InferenceSampler(torch.utils.data.sampler.Sampler):

    def __init__(self, size):
        self._size = int(size)
        assert size > 0

    def __iter__(self):
        yield from range(self._size)

    def __len__(self):
        return self._size


def evaluate_chat_model():
    # print('prompt:', prompt)
    random.seed(args.seed)
    summaries = []

    for ds_name in args.datasets:
        dataset = RefCOCODataset(
            test=ds_collections[ds_name],
            prompt=prompt,
            input_size=448, #default 448
            dynamic_image_size=args.dynamic,
            # use_thumbnail=use_thumbnail,
            max_num=args.max_num
        )
        # print('*****dataset',len(dataset))
        dataloader = torch.utils.data.DataLoader(
            dataset=dataset,
            sampler=InferenceSampler(len(dataset)),
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=False,
            collate_fn=partial(collate_fn, tokenizer=tokenizer),
        )

        outputs = []
        for _, (img, questions, bboxes, hws) in enumerate(tqdm(dataloader)):
            conv = conv_templates["llava_v1"].copy() #conv_llava_v1
            # pixel_values = pixel_values.to(torch.float16).cuda()

            generation_config = dict(
                num_beams=args.num_beams,
                max_new_tokens=100,
                min_new_tokens=1,
                do_sample=True if args.temperature > 0 else False,
                temperature=args.temperature,
            )


            images = img
            image_size = [image.size for image in images]
            # print('image_size:',image_size)
            image_tensor = process_images(images, image_processor, model.config)
            image_tensor = image_tensor.to('cuda', dtype=torch.float16)

            inp = "\n" + DEFAULT_IMAGE_TOKEN + '\n' + questions[0]

            conv.append_message(conv.roles[0], inp)
            conv.append_message(conv.roles[1], None)

            input_ids = (
                tokenizer_image_token(
                   conv.get_prompt(), tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
                )
                .unsqueeze(0)
                .to('cuda')
            )

            with torch.inference_mode():
                generated_id = model.generate(
                        inputs=input_ids,
                        images=image_tensor,
                        image_sizes=image_size,
                        do_sample=False,
                        max_new_tokens=32,
                        use_cache=True,
                    )
                # print('generated_id:',generated_id)

            generated_text = (
                tokenizer.decode(generated_id[0])
                .replace("<s>", "")
                .replace("</s>", "")
                .strip()
            )

            answer = [generated_text]
            print(answer)
            for bbox, hw, answer in zip(bboxes, hws, answer):
                outputs.append({
                    'answer': answer,
                    'gt_bbox': bbox,
                    'hw': hw,
                })

        if torch.cuda.is_available():
            # Perform the evaluation and write results
            print(f'Evaluating {ds_name} ...')
            # time_prefix = time.strftime('%y%m%d%H%M%S', time.localtime())
            results_file = f'{ds_name}.json'
            results_file = os.path.join(args.out_dir, results_file)
            json.dump(outputs, open(results_file, 'w'))

            correct = total_cnt = 0
            for i, output in enumerate(outputs):
                predict_bbox = re.findall(PATTERN, output['answer'])
                try:
                    predict_bbox = (float(predict_bbox[0][0]), float(predict_bbox[0][1]), float(predict_bbox[0][2]),
                                    float(predict_bbox[0][3]))
                except:
                    predict_bbox = (0., 0., 0., 0.)
                target_bbox = torch.tensor(output['gt_bbox'],
                                           dtype=torch.float32).view(-1, 4)
                predict_bbox = torch.tensor(predict_bbox,
                                            dtype=torch.float32).view(-1, 4)
                if predict_bbox.sum() >= 4:
                    predict_bbox = predict_bbox / 1000
                predict_bbox[:, 0::2] *= output['hw'][1]
                predict_bbox[:, 1::2] *= output['hw'][0]
                iou, _ = box_iou(predict_bbox, target_bbox)
                iou = iou.item()
                total_cnt += 1
                if iou >= 0.5:
                    correct += 1
                print(iou)

            print(f'Evaluating {ds_name} ...')
            print(f'Precision @ 1: {correct / total_cnt} \n')
            summaries.append([ds_name, f'Precision @ 1: {correct / total_cnt} \n'])
    
    # Write results to a single file after evaluation

    writer = open(os.path.join(args.out_dir, f'{args.save_name}.txt'), 'a')
    print(f"write results to file {os.path.join(args.out_dir, f'{args.save_name}.txt')}")
    for summary in summaries:
        print(summary)
        writer.write(f'{summary}\n')
    writer.close()
    
    


   

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default='')
    parser.add_argument('--model-path', type=str, default='liuhaotian/llava-v1.5-7b')
    parser.add_argument('--model-name', type=str, default='llava-v1.5-7b')
    parser.add_argument('--datasets', type=str, default='refcoco_val,refcoco_testA,refcoco_testB,'
                                                        'refcoco+_val,refcoco+_testA,refcoco+_testB,'
                                                        'refcocog_val,refcocog_test')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--num-workers', type=int, default=1)
    parser.add_argument('--num-beams', type=int, default=1)
    parser.add_argument('--out-dir', type=str, default='results')
    parser.add_argument('--save-name', type=str, default='eval_results')
    parser.add_argument('--sample', type=bool, default=False)
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--dynamic', action='store_true')
    parser.add_argument('--max-num', type=int, default=6)
    parser.add_argument('--load-in-8bit', action='store_true')
    parser.add_argument('--load-in-4bit', action='store_true')
    parser.add_argument('--auto', action='store_true')

    parser.add_argument('--use-fast-v', default=False, action='store_true', help='whether to use fast-v')
    parser.add_argument('--use_graph_attn', default=False, action='store_true', help='whether to use_graph_attn')
    parser.add_argument('--use_relative_attn', default=False, action='store_true', help='whether to use_relative_attn')
    parser.add_argument('--fast-v-sys-length', type=int, required=False, help='the length of system prompt')
    parser.add_argument('--fast-v-image-token-length', type=int, required=False, help='the length of image token')
    parser.add_argument('--fast-v-attention-ratio', type=float, default=0.5, help='the rank of attention matrix')
    parser.add_argument('--fast-v-agg-layer', type=int, required=False, help='the layer of attention matrix')
    parser.add_argument('--similarity_threshold', type=float, default=0.8, help='the rank of attention matrix')
    parser.add_argument('--pivot_ratio', type=float, default=0.5, help='the rank of attention matrix')
    parser.add_argument('--spatial_weight', type=float, default=1, help='the rank of attention matrix')
    

    args = parser.parse_args()

    if not os.path.exists(args.out_dir):
        os.makedirs(args.out_dir, exist_ok=True)

    args.datasets = args.datasets.split(',')
    # print('datasets:', args.datasets)
    assert args.batch_size == 1, 'Only batch size 1 is supported'



    PATTERN = re.compile(r'\[*\[(.*?),(.*?),(.*?),(.*?)\]\]*')

    # NOTE: modify here
    # model, tokenizer = load_model_and_tokenizer(args)
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        args.model_path, None, args.model_name, False, False, device="cuda"
    )
    if args.use_fast_v:
        d2pruner.apply_patch(model,
                            use_fast_v=args.use_fast_v,
                            use_graph_attn=args.use_graph_attn,   # OURS(DI+SD)
                            use_relative_attn=args.use_relative_attn, # OURS(DI)
                            use_dart=args.use_dart,
                            fast_v_sys_length = args.fast_v_sys_length,
                            fast_v_image_token_length = args.fast_v_image_token_length,
                            fast_v_attention_ratio = args.fast_v_attention_ratio,
                            fast_v_agg_layer = args.fast_v_agg_layer,    
                            spatial_weight=args.spatial_weight,

        )
    #FIXME
    image_size = 448
    prompt = 'Please provide the bounding box coordinate of the region this sentence describes: <ref>{}</ref> (Coordinate system: x-axis is horizontal, y-axis is vertical, with the top-left corner as the origin [0.0, 0.0] and the bottom-right corner as [1.0, 1.0])'


    evaluate_chat_model()
