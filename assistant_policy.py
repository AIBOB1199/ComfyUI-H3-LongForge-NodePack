"""Creative instructions and explicit context selection shared by both writers."""
from copy import deepcopy
INSTRUCTION_MODES=('BUILTIN','CUSTOM','CUSTOM + BUILTIN')
def validate(settings):
    mode=settings.get('instruction_mode','BUILTIN');custom=settings.get('custom_instructions','')
    if mode not in INSTRUCTION_MODES:raise ValueError('Choose Built-in, Custom, or Custom + built-in instructions.')
    if not isinstance(custom,str) or len(custom)>16000:raise ValueError('Custom instructions must be text, up to 16000 characters.')
    if mode!='BUILTIN' and not custom.strip():raise ValueError('Write custom instructions, or choose Built-in.')
    for key in ('context_story','context_references','context_tail'):
        if type(settings.get(key,True)) is not bool:raise ValueError('Assistant context switches must be true/false.')
def selected_context(context,settings):
    validate(settings);value=deepcopy(context)
    value['previous_prompt_omitted'] = not settings.get('context_story', True)
    if value['previous_prompt_omitted']:
        value['previous_prompt']=''
        if value.get('direction') == 'before':value['next_prompt']=''
    return value
def system_prompt(pipeline,context,settings,builtin):
    validate(settings);mode=settings.get('instruction_mode','BUILTIN')
    if mode=='BUILTIN':return builtin(pipeline,context)
    custom=settings['custom_instructions'].strip()
    if mode=='CUSTOM + BUILTIN':return builtin(pipeline,context)+'\n\nADDITIONAL USER WRITING INSTRUCTIONS:\n'+custom
    from .prompt_writer import HEADINGS, current_task_rules
    return (f'Write English MiniMax H3 {pipeline} scene prompts. Follow the user writing instructions below.\n'
        'OUTPUT CONTRACT: preserve the required scene fields, available reference labels and shot clock. '
        'Do not invent unseen source content. Required field names: '+', '.join(HEADINGS[pipeline])+'. '
        'When the task requires frame_alignment, put that field first. Follow the explicit single-card or scenario response format in the task. '
        'Output validation remains mandatory.'+current_task_rules(pipeline, context)+'\n\nUSER WRITING INSTRUCTIONS:\n'+custom)
def gather(context,settings,vae,gather_images):
    if not settings.get('vision',False):return [],[]
    value=deepcopy(context)
    if not settings.get('context_references',True):value.update(media_state='[]',frame_files=[],refmod_settings=None)
    tail=int(settings.get('tail_frames',4)) if settings.get('context_tail',True) else 0
    return gather_images(value,vae,int(settings.get('max_images',8)),tail)
