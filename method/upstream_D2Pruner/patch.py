import torch
import math
from typing import Type, Dict, Any, Tuple, Callable
import math
from typing import List, Optional, Tuple, Union
import random
from einops import rearrange
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss
from .utils import isinstance_str, init_generator
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast, SequenceClassifierOutputWithPast
import os
from transformers import AutoConfig
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaModel, _prepare_4d_causal_attention_mask, _prepare_4d_causal_attention_mask_for_sdpa, Cache, DynamicCache
from transformers.models.llama import LlamaConfig
from transformers.modeling_outputs import BaseModelOutputWithPast
save_base_count =0
def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
    
def apply_rotary_pos_emb(q, k, cos, sin, position_ids, unsqueeze_dim=1):
    cos = cos[position_ids].unsqueeze(unsqueeze_dim)
    sin = sin[position_ids].unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed
    
def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)
    
def make_layer_fn(block_class: Type[torch.nn.Module]) -> Type[torch.nn.Module]:
    class MyLlamaDecoderLayer(block_class):
        _parent = block_class
        def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_value: Optional[Tuple[torch.Tensor]] = None,
            output_attentions: Optional[bool] = False,
            use_cache: Optional[bool] = False,
            **kwargs,
        ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
            args=self._D2Pruner_info["args"]
            if "padding_mask" in kwargs:
                warnings.warn(
                    "Passing `padding_mask` is deprecated and will be removed in v4.37. Please make sure use `attention_mask` instead.`"
                )
            # print('output_attentions',output_attentions)
            residual = hidden_states
    
            hidden_states = self.input_layernorm(hidden_states)
            x_states = hidden_states
            # Self Attention
            if args["wopos_attnweights"]:
                hidden_states, self_attn_weights, present_key_value,wopos_attn_weights = self.self_attn(
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_value,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    **kwargs,
                )
            else:
                hidden_states, self_attn_weights, present_key_value, query_states, key_states, value_states= self.self_attn(
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_value,
                    output_attentions=output_attentions,
                    use_cache=use_cache,
                    **kwargs,
                )                
            hidden_states = residual + hidden_states
    
            # Fully Connected
            residual = hidden_states
            hidden_states = self.post_attention_layernorm(hidden_states)
            hidden_states = self.mlp(hidden_states)
            hidden_states = residual + hidden_states
    
            outputs = (hidden_states,)
    
            if output_attentions:
                outputs += (self_attn_weights,)
    
            if use_cache:
                outputs += (present_key_value,)
            if args["wopos_attnweights"]:
                return outputs,wopos_attn_weights 
            else:
                outputs += (x_states, query_states, key_states, value_states)
                return outputs
    return MyLlamaDecoderLayer
    
def make_attn_fn(block_class: Type[torch.nn.Module]) -> Type[torch.nn.Module]:
    class MyLlamaAttention(block_class):
        _parent = block_class
        def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_value: Optional[Cache] = None,
            output_attentions: bool = False,
            use_cache: bool = False,
            **kwargs,
        ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
            args=self._D2Pruner_info["args"]
            if "padding_mask" in kwargs:
                warnings.warn(
                    "Passing `padding_mask` is deprecated and will be removed in v4.37. Please make sure use `attention_mask` instead.`"
                )
    
            bsz, q_len, _ = hidden_states.size()
    
            if self.config.pretraining_tp > 1:
                key_value_slicing = (self.num_key_value_heads * self.head_dim) // self.config.pretraining_tp
                query_slices = self.q_proj.weight.split(
                    (self.num_heads * self.head_dim) // self.config.pretraining_tp, dim=0
                )
                key_slices = self.k_proj.weight.split(key_value_slicing, dim=0)
                value_slices = self.v_proj.weight.split(key_value_slicing, dim=0)
    
                query_states = [F.linear(hidden_states, query_slices[i]) for i in range(self.config.pretraining_tp)]
                query_states = torch.cat(query_states, dim=-1)
    
                key_states = [F.linear(hidden_states, key_slices[i]) for i in range(self.config.pretraining_tp)]
                key_states = torch.cat(key_states, dim=-1)
    
                value_states = [F.linear(hidden_states, value_slices[i]) for i in range(self.config.pretraining_tp)]
                value_states = torch.cat(value_states, dim=-1)
    
            else:
                query_states = self.q_proj(hidden_states)
                key_states = self.k_proj(hidden_states)
                value_states = self.v_proj(hidden_states)
    
            query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
            key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
            value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    
            kv_seq_len = key_states.shape[-2]
            if past_key_value is not None:
                if self.layer_idx is None:
                    raise ValueError(
                        f"The cache structure has changed since version v4.36. If you are using {self.__class__.__name__} "
                        "for auto-regressive decoding with k/v caching, please make sure to initialize the attention class "
                        "with a layer index."
                    )
                kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)
            
            cos, sin = self.rotary_emb(value_states, seq_len=position_ids.max().item() + 1)
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)
    
            if past_key_value is not None:
                cache_kwargs = {"sin": sin, "cos": cos}  # Specific to RoPE models
                key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)
    
            key_states = repeat_kv(key_states, self.num_key_value_groups)
            value_states = repeat_kv(value_states, self.num_key_value_groups)
    
            attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
    
            if attn_weights.size() != (bsz, self.num_heads, q_len, kv_seq_len):
                raise ValueError(
                    f"Attention weights should be of size {(bsz, self.num_heads, q_len, kv_seq_len)}, but is"
                    f" {attn_weights.size()}"
                )
    
            if attention_mask is not None:
                attn_weights = attn_weights + attention_mask
    
            # upcast attention to fp32
            attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
            attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)
            attn_output = torch.matmul(attn_weights, value_states)
    
            if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
                raise ValueError(
                    f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                    f" {attn_output.size()}"
                )
    
            attn_output = attn_output.transpose(1, 2).contiguous()
    
            attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)
    
            if self.config.pretraining_tp > 1:
                attn_output = attn_output.split(self.hidden_size // self.config.pretraining_tp, dim=2)
                o_proj_slices = self.o_proj.weight.split(self.hidden_size // self.config.pretraining_tp, dim=1)
                attn_output = sum([F.linear(attn_output[i], o_proj_slices[i]) for i in range(self.config.pretraining_tp)])
            else:
                attn_output = self.o_proj(attn_output)
    
            if not output_attentions:
                attn_weights = None
            if args["wopos_attnweights"]:
                return attn_output, attn_weights, past_key_value, wopos_attn_weights
            else:
                return attn_output, attn_weights, past_key_value, query_states, key_states, value_states 
    return MyLlamaAttention
        
def make_D2Pruner_fn(block_class: Type[torch.nn.Module]) -> Type[torch.nn.Module]:
    """
    Make a patched class on the fly so we don't have to import any specific modules.
    This patch applies ToMe to the forward function of the block.
    """

    class D2PrunerLlamaModel(block_class):
        _parent = block_class
        def __init__(self, config: LlamaConfig):
            self.last_attention = None
            super().__init__(config)
          
        def forward(
            self,
            input_ids: torch.LongTensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_values: Optional[List[torch.FloatTensor]] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
        ) -> Union[Tuple, BaseModelOutputWithPast]:
            
            args=self._D2Pruner_info["args"]
            output_attentions=True
            output_hidden_states=True
            use_cache = use_cache if use_cache is not None else self.config.use_cache
    
            return_dict = return_dict if return_dict is not None else self.config.use_return_dict
    
            # retrieve input_ids and inputs_embeds
            if input_ids is not None and inputs_embeds is not None:
                raise ValueError("You cannot specify both input_ids and inputs_embeds at the same time")
            elif input_ids is not None:
                batch_size, seq_length = input_ids.shape[:2]
            elif inputs_embeds is not None:
                batch_size, seq_length = inputs_embeds.shape[:2]
            else:
                raise ValueError("You have to specify either input_ids or inputs_embeds")
            # print('@@@batch_size, seq_length',batch_size, seq_length)
            if self.gradient_checkpointing and self.training:
                if use_cache:
                    print(
                        "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`..."
                    )
                    use_cache = False
    
            past_key_values_length = 0
            if use_cache:
                use_legacy_cache = not isinstance(past_key_values, Cache)
                if use_legacy_cache:
                    past_key_values = DynamicCache.from_legacy_cache(past_key_values)
                past_key_values_length = past_key_values.get_usable_length(seq_length)
    
    
            if position_ids is None:
                device = input_ids.device if input_ids is not None else inputs_embeds.device
                position_ids = torch.arange(
                    past_key_values_length, seq_length + past_key_values_length, dtype=torch.long, device=device
                )
                position_ids = position_ids.unsqueeze(0)
    
            if inputs_embeds is None:
                inputs_embeds = self.embed_tokens(input_ids)
    
            if self._use_flash_attention_2:
                # 2d mask is passed through the layers
                attention_mask = attention_mask if (attention_mask is not None and 0 in attention_mask) else None
            elif self._use_sdpa and not output_attentions:
                # output_attentions=True can not be supported when using SDPA, and we fall back on
                # the manual implementation that requires a 4D causal mask in all cases.
                attention_mask = _prepare_4d_causal_attention_mask_for_sdpa(
                    attention_mask,
                    (batch_size, seq_length),
                    inputs_embeds,
                    past_key_values_length,
                )
            else:
                # 4d mask is passed through the layers
                attention_mask = _prepare_4d_causal_attention_mask(
                    attention_mask, (batch_size, seq_length), inputs_embeds, past_key_values_length
                )
    
            # embed positions
            hidden_states = inputs_embeds
    
            # decoder layers
            all_hidden_states = () if output_hidden_states else None
            all_self_attns = () if output_attentions else None
            next_decoder_cache = None
            for decoder_layer in self.layers:
                if output_hidden_states:
                    all_hidden_states += (hidden_states,)
                # print('self.gradient_checkpointing,self.training',self.gradient_checkpointing,self.training)
                if self.gradient_checkpointing and self.training:
                    layer_outputs = self._gradient_checkpointing_func(
                            decoder_layer.__call__,
                            hidden_states,
                            attention_mask,
                            position_ids,
                            past_key_values,
                            output_attentions,
                            use_cache,
                        )                       
                else:
                    K = args["fast_v_agg_layer"]
                    ratio = args["fast_v_attention_ratio"]
                    SYS_LENGTH= args["fast_v_sys_length"] # 系统 token 的长度 
                    IMAGE_TOKEN_LENGTH = args["fast_v_image_token_length"] # 图像 token 的长度
                    ATTENTION_RANK=int(IMAGE_TOKEN_LENGTH*ratio)
                    MAX_NUM_TRUNCTION= ATTENTION_RANK
                    window_size=args["window_size"]
                    if decoder_layer.self_attn.layer_idx == K and seq_length > 1:
                        device = hidden_states.device
                        #################### OURS(DI) ####################
                       if args['use_relative_attn']:
                            pt_norm_path=f'/path/to/avg_attn/layer_{K-1}.pt'  # MODIFY
                            tensor_norm=torch.load(pt_norm_path).to(device)
                            # print(self.last_attention.shape,tensor_norm.shape)
                            image_attention_score = self.last_attention.mean(dim=1)[0][-1][SYS_LENGTH:SYS_LENGTH+IMAGE_TOKEN_LENGTH]
                            tensor_norm_score=tensor_norm.mean(dim=1)[0][-1][SYS_LENGTH:SYS_LENGTH+IMAGE_TOKEN_LENGTH]

                            image_attention_score=image_attention_score/(tensor_norm_score+1e-7)
                            top_attention_rank_index = image_attention_score.topk(int(IMAGE_TOKEN_LENGTH * ratio)).indices + SYS_LENGTH                                          
                        #################### OURS(DI+SD) ####################
                        elif args['use_graph_attn']:
                            pt_norm_path=f'/path/to/avg_attn/layer_{K-1}.pt'  # MODIFY
                            tensor_norm=torch.load(pt_norm_path).to(device)
                            # print(self.last_attention.shape,tensor_norm.shape)
                            image_attention_score = self.last_attention.mean(dim=1)[0][-1][SYS_LENGTH:SYS_LENGTH+IMAGE_TOKEN_LENGTH]
                            tensor_norm_score=tensor_norm.mean(dim=1)[0][-1][SYS_LENGTH:SYS_LENGTH+IMAGE_TOKEN_LENGTH]

                            image_attention_score=image_attention_score/(tensor_norm_score+1e-7) 
                            # from .select import select_diverse_tokens_with_pivots
                            from .graph import select_diverse_tokens_with_pivots
                            features= hidden_states[0,SYS_LENGTH:SYS_LENGTH+IMAGE_TOKEN_LENGTH,:]
                            R=int(IMAGE_TOKEN_LENGTH * ratio)
                            top_attention_rank_index = select_diverse_tokens_with_pivots(features, R,image_attention_score, similarity_threshold=args['similarity_threshold'], pivot_ratio=args['pivot_ratio'],spatial_weight=args["spatial_weight"],l1_weight=0,div_weigth=0)+ SYS_LENGTH
                            if args['save_pt']:
                                os.makedirs(args['save_path'], exist_ok=True)
                                attn_path=os.path.join(args['save_path'],'attn.pt')
                                index_path=os.path.join(args['save_path'],'index.pt')
                                torch.save(image_attention_score,attn_path)
                                save_index=top_attention_rank_index-SYS_LENGTH
                                torch.save(save_index,index_path)
                        ############# DART
                        elif args['use_dart']:
                            last_layer_state = layer_outputs[0]
                            last_layer_state = self.norm(last_layer_state)
                            any_states = layer_outputs[-2]  # key_states
                            pivot_image_token = 4
                            pivot_text_token = 4
                            device = last_layer_state.device
                            
                            TOKEN_TOPK = math.ceil((MAX_NUM_TRUNCTION if MAX_NUM_TRUNCTION is not None else ATTENTION_RANK ) // (pivot_image_token + pivot_text_token))                                
                            any_states = any_states.permute(0, 2, 1, 3).reshape(any_states.shape[0], any_states.shape[2], -1)
                            k_states_image_token = any_states[0][SYS_LENGTH:SYS_LENGTH+IMAGE_TOKEN_LENGTH, :] # [576,4096]
                            k_states_query_token = any_states[0][SYS_LENGTH+IMAGE_TOKEN_LENGTH:, :]
                            k_states_image_token_L1_norm = torch.norm(k_states_image_token, p=1, dim=-1)
                            k_states_query_token_L1_norm = torch.norm(k_states_query_token, p=1, dim=-1)  
                            image_indices = (k_states_image_token_L1_norm.topk(pivot_image_token).indices + SYS_LENGTH).tolist() 
                            query_indices = (k_states_query_token_L1_norm.topk(pivot_text_token).indices + SYS_LENGTH + IMAGE_TOKEN_LENGTH).tolist()
                            indices_set = set(image_indices + query_indices) #Pivot token indices
                    
                            valid_indices = set(range(SYS_LENGTH, SYS_LENGTH + IMAGE_TOKEN_LENGTH)) - set(image_indices) # 非pivot的image token
                            valid_indices_list = list(valid_indices) 

                            for item in list(indices_set): # 遍历每个pivot TOKEN，找到最不相似的TOKEN_TOPK 个iamge token
                                valid_vectors = last_layer_state[0][valid_indices_list, :] #（vaild_image_num,c）
                                
                                cos_sim = -torch.nn.functional.cosine_similarity(last_layer_state[0][item, :], valid_vectors, dim=-1)
                                top_k_indices = cos_sim.topk(TOKEN_TOPK).indices # Consine Sim 的值最小 image token
                    
                                top_k_real_indices = [valid_indices_list[i] for i in top_k_indices]
                                indices_set.update(top_k_real_indices) # 将选中的差异最大的image token 加入到indices_set 中
                                valid_indices.difference_update(top_k_real_indices) # 移除选中的image token 
                                valid_indices_list = list(valid_indices)  
                    
                            indices_set.difference_update(query_indices) #移除text pivot token
                    
                            top_attention_rank_index = torch.tensor(list(indices_set), device=device)
                            top_attention_rank_index=top_attention_rank_index[:ATTENTION_RANK]
                            if args['save_pt']:
                                image_attention_score = self.last_attention.mean(dim=1)[0][-1][SYS_LENGTH:SYS_LENGTH+IMAGE_TOKEN_LENGTH] 
                                os.makedirs(args['save_path'], exist_ok=True)
                                attn_path=os.path.join(args['save_path'],'attn.pt')
                                index_path=os.path.join(args['save_path'],'index.pt')
                                torch.save(image_attention_score,attn_path)
                                save_index=top_attention_rank_index-SYS_LENGTH
                                torch.save(save_index,index_path) 
                        ############# FASTV
                        else: 
                            image_attention_score = self.last_attention.mean(dim=1)[0][-1][SYS_LENGTH:SYS_LENGTH+IMAGE_TOKEN_LENGTH] 
                            
                            top_attention_rank_index = image_attention_score.topk(int(IMAGE_TOKEN_LENGTH * ratio)).indices + SYS_LENGTH

                        keep_indexs = torch.cat((torch.arange(SYS_LENGTH,device=device), top_attention_rank_index, torch.arange(SYS_LENGTH+IMAGE_TOKEN_LENGTH,seq_length,device=device)))
                        

                        keep_indexs = keep_indexs.sort().values
                        hidden_states = hidden_states[:,keep_indexs,:]

                        if attention_mask is not None:
                            attention_mask = attention_mask[:,:,:hidden_states.shape[1],:hidden_states.shape[1]]

                        position_ids = keep_indexs.unsqueeze(0)

                    if seq_length ==1 and attention_mask is not None:
                        attention_mask = attention_mask[:,:,:hidden_states.shape[1],:hidden_states.shape[1]]    

                    layer_outputs = decoder_layer(
                            hidden_states,
                            attention_mask=attention_mask,
                            position_ids=position_ids,
                            past_key_value=past_key_values,
                            output_attentions=output_attentions,
                            use_cache=use_cache,
                        ) 
                    self.last_attention = layer_outputs[1]
                       
                hidden_states = layer_outputs[0]
    

                    
                if use_cache:
                    next_decoder_cache = layer_outputs[2 if output_attentions else 1]
    
                if output_attentions:
                    all_self_attns += (layer_outputs[1],)
    
            hidden_states = self.norm(hidden_states)
            
            # add hidden states from the last decoder layer
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
            
            next_cache = None
            if use_cache:
                next_cache = next_decoder_cache.to_legacy_cache() if use_legacy_cache else next_decoder_cache
            if not return_dict:
                return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None)
            return BaseModelOutputWithPast(
                last_hidden_state=hidden_states,
                past_key_values=next_cache,
                hidden_states=all_hidden_states,
                attentions=all_self_attns,
            )        
            
    return D2PrunerLlamaModel


def apply_patch(
        model: torch.nn.Module,
        use_fast_v:bool=True,
        use_dart:bool=False,
        use_graph_attn:bool=False,
        use_relative_attn:bool=False,
        fast_v_attention_ratio:float=0.5,
        fast_v_agg_layer:int =2,
        fast_v_sys_length:int= 35,
        fast_v_image_token_length:int =576,
        similarity_threshold:float=0.8,
        pivot_ratio:float=0.7,
        spatial_weight:float=0.5,  
):
    
    model._D2Pruner_info = {
        "hooks": [],
        "args": {
            "use_fast_v":use_fast_v,
            "use_dart":use_dart,
            "use_graph_attn":use_graph_attn,
            "use_relative_attn":use_relative_attn,
            "fast_v_sys_length":fast_v_sys_length,
            "fast_v_image_token_length": fast_v_image_token_length,
            "fast_v_attention_ratio":fast_v_attention_ratio,
            "fast_v_agg_layer":fast_v_agg_layer,
            "similarity_threshold":similarity_threshold,
            "pivot_ratio":pivot_ratio,
            "spatial_weight":spatial_weight,
        }
    }

    for _, module in model.named_modules():
        if isinstance_str(module, "LlavaLlamaModel"):
            module.__class__ = make_D2Pruner_fn(module.__class__)
            module._D2Pruner_info = model._D2Pruner_info
        
        if isinstance_str(module, "LlamaDecoderLayer"):
            module.__class__ = make_layer_fn(module.__class__)
            module._D2Pruner_info = model._D2Pruner_info
        if isinstance_str(module, "LlamaAttention"):
            module.__class__ = make_attn_fn(module.__class__)
            module._D2Pruner_info = model._D2Pruner_info

        
    return model
    
