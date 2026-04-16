import sys
sys.path.append("/home/ecnu01/workspace/QuaRot")  # 绝对路径
sys.path.append("/home/ecnu01/workspace/QuaRot/third-party/fast-hadamard-transform")

import torch
from torch import nn
from transformers import AutoProcessor, LlavaForConditionalGeneration
from transformers.models.llava.modeling_llava import LlavaCausalLMOutputWithPast

from transformers.models.llama.modeling_llama import LlamaMLP
from transformers.modeling_utils import no_init_weights
from transformers import AutoTokenizer, AutoImageProcessor, LlavaProcessor


import quarot
from e2e.quantized_llama import modeling_llama
from e2e.checkpoint_utils import data_utils, gptq_utils, rotation_utils
from quarot.functional import pack_i4

import json
from PIL import Image
from typing import List, Optional, Tuple, Union




class QuarotLlavaForConditionalGeneration(LlavaForConditionalGeneration):
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args, **kwargs):
        """
        重写 from_pretrained 方法
        """
        model = super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)

        # global_config = model.config
        # print(global_config) # LlavaConfig
        # print(type(global_config))
        
        device = model.device
        print(f"device: {device}")

        args = QuantArgs(pretrained_model_name_or_path, w_groupsize=-1, w_bits=4, w_asym=False, w_clip=False)
        new_language_model = apply_quarot_to_llava_language_model(args, model.language_model).to(device)
        print(f"new_language_model.device: {new_language_model.device}")

        model.language_model = new_language_model
        
        return model

    # def forward(
    #     self,
    #     input_ids: torch.LongTensor = None,
    #     pixel_values: torch.FloatTensor = None,
    #     attention_mask: Optional[torch.Tensor] = None,
    #     position_ids: Optional[torch.LongTensor] = None,
    #     past_key_values: Optional[List[torch.FloatTensor]] = None,
    #     inputs_embeds: Optional[torch.FloatTensor] = None,
    #     vision_feature_layer: Optional[int] = None,
    #     vision_feature_select_strategy: Optional[str] = None,
    #     labels: Optional[torch.LongTensor] = None,
    #     use_cache: Optional[bool] = None,
    #     output_attentions: Optional[bool] = None,
    #     output_hidden_states: Optional[bool] = None,
    #     return_dict: Optional[bool] = None,
    # ) -> Union[Tuple, LlavaCausalLMOutputWithPast]:
    #     r"""
    #     Args:
    #         labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
    #             Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
    #             config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
    #             (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

    #     Returns:

    #     Example:

    #     ```python
    #     >>> from PIL import Image
    #     >>> import requests
    #     >>> from transformers import AutoProcessor, LlavaForConditionalGeneration

    #     >>> model = LlavaForConditionalGeneration.from_pretrained("llava-hf/llava-1.5-7b-hf")
    #     >>> processor = AutoProcessor.from_pretrained("llava-hf/llava-1.5-7b-hf")

    #     >>> prompt = "<image>\nUSER: What's the content of the image?\nASSISTANT:"
    #     >>> url = "https://www.ilankelman.org/stopsigns/australia.jpg"
    #     >>> image = Image.open(requests.get(url, stream=True).raw)

    #     >>> inputs = processor(text=prompt, images=image, return_tensors="pt")

    #     >>> # Generate
    #     >>> generate_ids = model.generate(**inputs, max_length=30)
    #     >>> processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    #     "\nUSER: What's the content of the image?\nASSISTANT: The image features a stop sign on a street corner"
    #     ```"""

    #     output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
    #     output_hidden_states = (
    #         output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
    #     )
    #     return_dict = return_dict if return_dict is not None else self.config.use_return_dict
    #     vision_feature_layer = (
    #         vision_feature_layer if vision_feature_layer is not None else self.config.vision_feature_layer
    #     )
    #     vision_feature_select_strategy = (
    #         vision_feature_select_strategy
    #         if vision_feature_select_strategy is not None
    #         else self.config.vision_feature_select_strategy
    #     )

    #     if inputs_embeds is None:
    #         # 1. Extra the input embeddings
    #         inputs_embeds = self.get_input_embeddings()(input_ids)

    #         # 2. Merge text and images
    #         if pixel_values is not None and input_ids.shape[1] != 1:
    #             image_outputs = self.vision_tower(pixel_values, output_hidden_states=True)
    #             # this is not memory efficient at all (output_hidden_states=True) will save all the hidden stated.
    #             selected_image_feature = image_outputs.hidden_states[vision_feature_layer]

    #             if vision_feature_select_strategy == "default":
    #                 selected_image_feature = selected_image_feature[:, 1:]
    #             elif vision_feature_select_strategy == "full":
    #                 selected_image_feature = selected_image_feature
    #             else:
    #                 raise ValueError(
    #                     f"Unexpected select feature strategy: {self.config.vision_feature_select_strategy}"
    #                 )

    #             image_features = self.multi_modal_projector(selected_image_feature)
    #             inputs_embeds, attention_mask, labels, position_ids = self._merge_input_ids_with_image_features(
    #                 image_features, inputs_embeds, input_ids, attention_mask, labels
    #             )
    #             if labels is None:
    #                 labels = torch.full_like(attention_mask, self.config.ignore_index).to(torch.long)
    #         else:
    #             # In case input_ids.shape[1] == 1 & pixel_values==None & past_key_values != None, we are in the case of
    #             # generation with cache
    #             if past_key_values is not None and pixel_values is not None and input_ids.shape[1] == 1:
    #                 # Retrieve the first layer to inspect the logits and mask out the hidden states
    #                 # that are set to 0
    #                 first_layer_past_key_value = past_key_values[0][0][:, :, :, 0]

    #                 # Sum all dimensions of head_dim (-2) to avoid random errors such as: https://github.com/huggingface/transformers/pull/28032#issuecomment-1863691941
    #                 batch_index, non_attended_tokens = torch.where(first_layer_past_key_value.float().sum(-2) == 0)

    #                 # Get the target length
    #                 target_seqlen = first_layer_past_key_value.shape[-1] + 1

    #                 extended_attention_mask = torch.ones(
    #                     (attention_mask.shape[0], target_seqlen - attention_mask.shape[1]),
    #                     dtype=attention_mask.dtype,
    #                     device=attention_mask.device,
    #                 )

    #                 # Filter out only the tokens that can be un-attended, this can happen
    #                 # if one uses Llava + Fused modules where the cache on the
    #                 # first iteration is already big enough, or if one passes custom cache
    #                 valid_indices = non_attended_tokens < extended_attention_mask.size(-1)
    #                 new_batch_index = batch_index[valid_indices]
    #                 new_non_attended_tokens = non_attended_tokens[valid_indices]

    #                 # Zero-out the places where we don't need to attend
    #                 extended_attention_mask[new_batch_index, new_non_attended_tokens] = 0

    #                 attention_mask = torch.cat((attention_mask, extended_attention_mask), dim=1)
    #                 position_ids = torch.sum(attention_mask, dim=1).unsqueeze(-1) - 1

    #     outputs = self.language_model(
    #         # input_ids=input_ids,
    #         attention_mask=attention_mask,
    #         position_ids=position_ids,
    #         past_key_values=past_key_values,
    #         inputs_embeds=inputs_embeds,
    #         use_cache=use_cache,
    #         output_attentions=output_attentions,
    #         output_hidden_states=output_hidden_states,
    #         return_dict=return_dict,
    #     )

    #     logits = outputs[0]

    #     loss = None
    #     if labels is not None:
    #         # Shift so that tokens < n predict n
    #         if attention_mask is not None:
    #             shift_attention_mask = attention_mask[..., 1:]
    #             shift_logits = logits[..., :-1, :][shift_attention_mask.to(logits.device) != 0].contiguous()
    #             shift_labels = labels[..., 1:][shift_attention_mask.to(labels.device) != 0].contiguous()
    #         else:
    #             shift_logits = logits[..., :-1, :].contiguous()
    #             shift_labels = labels[..., 1:].contiguous()
    #         # Flatten the tokens
    #         loss_fct = nn.CrossEntropyLoss()
    #         loss = loss_fct(
    #             shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1).to(shift_logits.device)
    #         )

    #     if not return_dict:
    #         output = (logits,) + outputs[1:]
    #         return (loss,) + output if loss is not None else output

    #     return LlavaCausalLMOutputWithPast(
    #         loss=loss,
    #         logits=logits,
    #         past_key_values=outputs.past_key_values,
    #         hidden_states=outputs.hidden_states,
    #         attentions=outputs.attentions,
    #     )


class QuantArgs:
    def __init__(self, model_path: str, w_groupsize: int, w_bits: int, w_asym: bool, w_clip: bool):
        self.model_path = model_path
        self.w_groupsize = w_groupsize
        self.w_bits = w_bits
        self.w_asym = w_asym
        self.w_clip = w_clip





def apply_quarot_to_llava_language_model(args, model):
    '''
    model: llava.language_model
    '''
    device = model.device
    print(">>>>>>>>> apply_quarot_to_llava_language_model")
    print(f"device: {device}")

    # device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
    model.seqlen = 2048
    rotation_utils.fuse_layer_norms(model)
    rotation_utils.rotate_model(model)
    quantizers = gptq_utils.rtn_fwrd(model, device, args)

    # if not args.w_rtn:
    #     trainloader = data_utils.get_loaders(
    #         args.cal_dataset, nsamples=args.nsamples,
    #         seed=args.seed, model=args.pretraiend_path_or_name,
    #         seqlen=model.seqlen, eval_mode=False
    #     )
    #     quantizers = gptq_utils.gptq_fwrd(model, trainloader, device, args)
    # else:
    #     quantizers = gptq_utils.rtn_fwrd(model, device, args)


    old_dict = model.state_dict()
    key_maps = {
        "mlp.down_proj": "mlp.down_proj.2",
        "self_attn.o_proj": "self_attn.o_proj.1"
    }
    bad_key_names = {
        "post_attention_layernorm.weight",
        "input_layernorm.weight"
    }
    def _get_new_key(key):
        new_key = key
        for old_name, new_name in key_maps.items():
            new_key = new_key.replace(old_name, new_name)
        return new_key
    
    def _keep_key(key):
        return all(bad_name not in key for bad_name in bad_key_names)

    new_dict = {_get_new_key(key): value for key, value in old_dict.items() if _keep_key(key)}
    for key, value in quantizers.items():
        new_key = _get_new_key(key)
        weight_scales = value.scale
        new_dict[f"{new_key}.weight_scales"] = weight_scales
        weight_matrix = new_dict[f"{new_key}.weight"]
        int_rounded_weight = (weight_matrix/weight_scales).round()
        new_dict[f"{new_key}.weight"] = pack_i4(int_rounded_weight.to(torch.int8))

    config = modeling_llama.QuarotLlamaConfig.from_pretrained(
        args.model_path,
        # attn_implementation="flash_attention_2"
    )
    torch.set_default_dtype(torch.float16)
    with no_init_weights(): 
        new_model = modeling_llama.QuarotLlamaForCausalLM(config=config)

    result = new_model.load_state_dict(new_dict, strict=False)
    assert all("had_rem_dim" in key for key in result.missing_keys), result
    assert len(result.unexpected_keys) == 0, result

    new_model = new_model.cpu()
    return new_model



    



model_path = "/home/ecnu01/workspace/models/llava-1.5-7b-hf"
# quarot off
# model_quarot = LlavaForConditionalGeneration.from_pretrained(
#     model_path, device_map='auto', torch_dtype=torch.float16, low_cpu_mem_usage=True
# ).eval()
# print(model_quarot)

# quarot on
model_quarot = QuarotLlavaForConditionalGeneration.from_pretrained(
    model_path, device_map='auto', torch_dtype=torch.float16, low_cpu_mem_usage=True
)
model_quarot.eval()
# print(model_quarot)

print("Model loaded.")


tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)

image_processor = AutoImageProcessor.from_pretrained(model_path)

processor = LlavaProcessor(
    tokenizer=tokenizer,
    image_processor=image_processor
)

print("Processor loaded.")


prompt = "USER: Describe this image in detail.<image> ASSISTANT:"

raw_image = Image.open("/home/ecnu01/workspace/awq_learn/sample_img/sample2.jpg")
inputs = processor(images=raw_image, text=prompt, return_tensors='pt').to("cuda")
print(type(inputs))
# print(inputs)
print(inputs.keys()) # dict_keys(['input_ids', 'attention_mask', 'pixel_values'])
print(f"inputs['input_ids'].shape: {inputs['input_ids'].shape}")
# print(f"inputs['attention_mask'].shape: {inputs['attention_mask'].shape}")
# print(f"inputs['pixel_values'].shape: {inputs['pixel_values'].shape}")

# quarot off
# outputs = model_quarot.generate(
#     **inputs,
#     max_new_tokens=256
# )

# quarot on
outputs = model_quarot.generate(
    input_ids=inputs['input_ids'],
    attention_mask=inputs['attention_mask'],
    pixel_values=inputs['pixel_values'],
    use_cache=False,
    max_new_tokens=256
)

print(f"outputs.shape: {outputs.shape}")
print(f"outputs: {outputs}")


print(processor.decode(outputs[0], skip_special_tokens=True, clean_up_tokenization_spaces=False))

