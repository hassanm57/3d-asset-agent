import * as mock from './mock'
import { api as server } from './server'

/** VITE_SERVER=1: talk to the job server on the GPU PC. Otherwise replay the recorded demo runs. */
export const live = import.meta.env.VITE_SERVER === '1'
export const api = live ? server : mock.api
export const demo = mock.demo
