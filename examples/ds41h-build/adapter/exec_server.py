"""Call from the wrapper at the vllm serve argv boundary, preserving process identity."""
import os,sys
from pathlib import Path
from config import check,normalized,settings,RUN
def main():
    binary=Path(os.environ['VIRTUAL_ENV'])/'bin/vllm'
    check(binary.is_file() and os.access(binary,os.X_OK),'missing vLLM binary')
    check(binary.resolve() not in (Path(__file__).resolve(),(Path(__file__).parent/'bin/vllm').resolve()),'recursion')
    args=sys.argv[1:]
    if args[:1]==['serve']:
        args=['serve',*normalized(args[1:])]
        check('--tool-parser-plugin' in args,'missing tool parser plugin')
        check(args[1]=='/data-volume','unexpected model root')
        for key,val in settings(os.environ['DS41H_PROFILE']).items():
            check(os.environ.get(key)==val,'unexpected resolved '+key)
        (RUN/"argv-ok").write_text(str(os.getpid()))
    os.execv(str(binary),[str(binary),*args])
if __name__=='__main__':main()
