// Machine-readable binding for an external profiler. No numeric trace
// is produced here. Pass --example only for the local projection fixture.
import { executionTree } from '../src/lib/atlas-execution.js';
import { instructions } from '../src/lib/atlas-instructions.js';
import { timingTemplate } from '../src/lib/atlas-durations.js';

const [model,variant,step,layer,op,fixture]=process.argv.slice(2);
const tree=executionTree(model,Number(step)-1,Number(layer)-1,{fused:variant==='fused'});
const source=op==='ops'?null:instructions(tree,op,variant);
console.log(JSON.stringify(timingTemplate(tree,source,{example:fixture==='--example'})));
