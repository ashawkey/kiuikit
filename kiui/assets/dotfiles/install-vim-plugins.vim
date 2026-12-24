" Vundle's interactive :PluginInstall reports clone failures in its window
" without necessarily returning a failing exit status. Check each result.
try
  if empty(get(g:, 'vundle#bundles', []))
    throw 'Vundle did not register any plugins'
  endif
  for bundle in g:vundle#bundles
    if vundle#installer#install(0, bundle.name_spec) ==# 'error'
      throw 'Could not install ' . bundle.name_spec
    endif
  endfor
  if vundle#installer#helptags(g:vundle#bundles)
    throw 'Could not generate Vundle help tags'
  endif
  runtime plugin/oscyank.vim
  if !exists('*OSCYankRegister')
    throw 'vim-oscyank did not load'
  endif
catch
  for detail in get(g:, 'vundle#log', [])
    echomsg detail
  endfor
  echomsg v:exception
  cquit
endtry
qall
