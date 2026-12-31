const fs = require('node:fs')
const path = require('node:path')
const Module = require('node:module')
const MarkdownIt = require('markdown-it')

const roots = process.env.VSCODE_APP ? [path.resolve(process.env.VSCODE_APP)] : [
  ...process.env.PATH.split(path.delimiter).filter(x => /Microsoft VS Code[\\/]bin/i.test(x)).map(x => path.dirname(x)),
  '/Applications/Visual Studio Code.app', '/usr/share/code', '/opt/visual-studio-code'
]
function find(root) {
  if (!fs.existsSync(root)) return []
  const versions = fs.readdirSync(root).filter(x => /^[a-f0-9]{10}$/i.test(x))
  return ['', 'Contents/Resources/app', 'resources/app', ...versions.map(x => x+'/resources/app')]
    .map(x => path.join(root,x,'extensions/markdown-math/dist/extension.js'))
    .filter(x => fs.existsSync(x))
}
const ext = roots.flatMap(find).sort((a,b)=>fs.statSync(b).mtimeMs-fs.statSync(a).mtimeMs)[0]
if (!ext) throw Error('Set VSCODE_APP to the VS Code install or resources/app directory')
const load = Module._load
const workspace = {getConfiguration:()=>({get:(_,value)=>value}),onDidChangeConfiguration(){}}
Module._load = function(id,...args) {
  return id === 'vscode' ? {workspace} : load.call(this,id,...args)
}
const md = require(ext).activate({subscriptions:[]}).extendMarkdownIt(new MarkdownIt())
Module._load = load

function files(dir) {
  return fs.readdirSync(dir,{withFileTypes:true}).flatMap(e=>{
    const p = path.join(dir,e.name)
    if (e.isDirectory()) return e.name.startsWith('.') || e.name==='node_modules' ? [] : files(p)
    return /\.md$/i.test(p) ? [p] : []
  })
}
const paths = process.argv.length>2 ? process.argv.slice(2) : files('.')
for (const file of paths) {
  function fail(msg) { console.error(file,msg); process.exitCode=1 }
  function inspect(tokens) {
    for (const t of tokens) {
      if (t.type==='text' && t.content.includes('$')) fail('Unrendered dollar in '+t.content)
      const url=t.attrGet('href') || t.attrGet('src')
      if (url && !/^(?:[a-z]+:|\/\/|#)/i.test(url)) {
        const dest=decodeURIComponent(url.split(/[?#]/)[0])
        if (!fs.existsSync(path.resolve(path.dirname(file),dest))) fail('Missing '+url)
      }
      if (t.children) inspect(t.children)
    }
  }
  const env={}
  const tokens=md.parse(fs.readFileSync(file,'utf8'),env)
  inspect(tokens)
  const html=md.renderer.render(tokens,md.options,env)
  if (/katex-error|KaTeX parse error|class="error"/i.test(html)) fail('Math rendering failed')
}
console.log('Checked',paths.length,'Markdown files')
